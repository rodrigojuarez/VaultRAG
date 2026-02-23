using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using DotNetEnv;
using Qdrant.Client;
using Qdrant.Client.Grpc;

var exitCode = await RunAsync(args);
return exitCode;

static async Task<int> RunAsync(string[] args)
{
    LoadDotEnvFromCurrentOrParents();
    var options = IngestOptions.Parse(args);

    if (options.ShowHelp)
    {
        Console.WriteLine(IngestOptions.HelpText);
        return 0;
    }

    if (string.IsNullOrWhiteSpace(options.VaultPath))
    {
        Console.Error.WriteLine("Missing required --vault option.");
        Console.Error.WriteLine(IngestOptions.HelpText);
        return 2;
    }

    if (!Directory.Exists(options.VaultPath))
    {
        Console.Error.WriteLine($"Vault path does not exist: {options.VaultPath}");
        return 2;
    }

    Directory.CreateDirectory(Path.GetDirectoryName(options.StateFilePath)!);
    var state = await IngestStateStore.LoadAsync(options.StateFilePath);

    using var httpClient = new HttpClient { Timeout = TimeSpan.FromMinutes(2) };
    var embeddingsClient = new OpenAiCompatEmbeddingsClient(
        httpClient,
        new Uri(options.EmbeddingsBaseUrl, UriKind.Absolute),
        options.EmbeddingsModel,
        options.ApiKey);

    var qdrantClient = new QdrantClient(
        new Uri(options.QdrantUrl, UriKind.Absolute),
        apiKey: string.IsNullOrWhiteSpace(options.QdrantApiKey) ? null : options.QdrantApiKey);

    var currentFiles = VaultLoader.EnumerateMarkdownFiles(options.VaultPath, options.ExcludedFolders).ToList();
    var currentSet = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

    var indexedFiles = 0;
    var skippedFiles = 0;
    var totalChunks = 0;
    var collectionEnsured = false;

    foreach (var file in currentFiles)
    {
        var relativePath = Path.GetRelativePath(options.VaultPath, file).Replace("\\", "/");
        currentSet.Add(relativePath);

        var contentHash = FileHasher.Sha256(file);
        state.Files.TryGetValue(relativePath, out var existing);

        if (!options.ForceReindex &&
            existing is not null &&
            existing.ContentHash.Equals(contentHash, StringComparison.OrdinalIgnoreCase))
        {
            skippedFiles++;
            continue;
        }

        var note = VaultLoader.LoadNote(options.VaultPath, file);
        var chunks = Chunker.ChunkMarkdown(note.MarkdownBody, options.MaxTokensPerChunk, options.OverlapTokens);

        if (chunks.Count == 0)
        {
            if (existing is not null && existing.PointIds.Count > 0)
            {
                await qdrantClient.DeleteAsync(options.Collection, existing.PointIds, cancellationToken: CancellationToken.None);
            }

            state.Files[relativePath] = new IndexedFileState(contentHash, []);
            indexedFiles++;
            continue;
        }

        var embeddings = await embeddingsClient.EmbedManyAsync(chunks, options.EmbeddingBatchSize, CancellationToken.None);
        if (embeddings.Count != chunks.Count)
        {
            throw new InvalidOperationException(
                $"Embedding response count mismatch for '{relativePath}'. Expected {chunks.Count}, got {embeddings.Count}.");
        }

        var vectorSize = embeddings[0].Length;
        if (!collectionEnsured)
        {
            await EnsureCollectionAsync(qdrantClient, options.Collection, vectorSize);
            collectionEnsured = true;
        }

        var pointIds = new List<Guid>(chunks.Count);
        var points = new List<PointStruct>(chunks.Count);

        for (var i = 0; i < chunks.Count; i++)
        {
            var pointId = DeterministicIds.From(relativePath, i);
            pointIds.Add(pointId);

            points.Add(new PointStruct
            {
                Id = pointId,
                Vectors = embeddings[i],
                Payload =
                {
                    ["source_path"] = relativePath,
                    ["title"] = note.Title,
                    ["chunk_index"] = i,
                    ["text"] = chunks[i]
                }
            });
        }

        await qdrantClient.UpsertAsync(options.Collection, points, cancellationToken: CancellationToken.None);
        state.Files[relativePath] = new IndexedFileState(contentHash, pointIds);
        indexedFiles++;
        totalChunks += chunks.Count;
    }

    var removed = state.Files.Keys.Where(path => !currentSet.Contains(path)).ToList();
    foreach (var removedPath in removed)
    {
        var removedState = state.Files[removedPath];
        if (removedState.PointIds.Count > 0)
        {
            await qdrantClient.DeleteAsync(options.Collection, removedState.PointIds, cancellationToken: CancellationToken.None);
        }
        state.Files.Remove(removedPath);
    }

    await IngestStateStore.SaveAsync(options.StateFilePath, state);

    Console.WriteLine($"Ingestion complete. Indexed files: {indexedFiles}, skipped unchanged: {skippedFiles}, chunks upserted: {totalChunks}, removed files: {removed.Count}.");
    return 0;
}

static async Task EnsureCollectionAsync(QdrantClient client, string collectionName, int vectorSize)
{
    if (await client.CollectionExistsAsync(collectionName, CancellationToken.None))
    {
        return;
    }

    await client.CreateCollectionAsync(
        collectionName: collectionName,
        vectorsConfig: new VectorParams
        {
            Size = (uint)vectorSize,
            Distance = Distance.Cosine
        },
        cancellationToken: CancellationToken.None);
}

static void LoadDotEnvFromCurrentOrParents()
{
    var dir = new DirectoryInfo(Directory.GetCurrentDirectory());
    while (dir is not null)
    {
        var envPath = Path.Combine(dir.FullName, ".env");
        if (File.Exists(envPath))
        {
            Env.Load(envPath);
            return;
        }
        dir = dir.Parent;
    }
}

internal sealed record IngestOptions(
    string VaultPath,
    string Collection,
    string QdrantUrl,
    string? QdrantApiKey,
    string EmbeddingsBaseUrl,
    string EmbeddingsModel,
    string? ApiKey,
    int MaxTokensPerChunk,
    int OverlapTokens,
    int EmbeddingBatchSize,
    string StateFilePath,
    bool ForceReindex,
    bool ShowHelp,
    IReadOnlyList<string> ExcludedFolders)
{
    public const string HelpText =
        """
        VaultRAG.Ingest
          --vault <path>                 Required path to Obsidian vault.
          --collection <name>            Qdrant collection name (default: vaultrag_notes).
          --qdrant-url <url>             Qdrant gRPC URL (default: http://localhost:6334).
          --embeddings-base-url <url>    OpenAI-compatible base URL ending with /v1 (default from .env + OLLAMA_PORT).
          --embeddings-model <name>      Embedding model (default: EMBEDDING_MODEL, then OLLAMA_MODEL, then nomic-embed-text).
          --state-file <path>            Local state file for incremental indexing.
          --max-tokens <n>               Approx max tokens per chunk (default: 120).
          --overlap-tokens <n>           Token overlap between chunks (default: 25).
          --batch-size <n>               Embedding batch size (default: 16).
          --force-reindex                Re-index all files regardless of hash.
          --help                         Show help.
        """;

    public static IngestOptions Parse(string[] args)
    {
        var values = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var flags = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        for (var i = 0; i < args.Length; i++)
        {
            var arg = args[i];
            if (!arg.StartsWith("--", StringComparison.Ordinal))
            {
                continue;
            }

            if (i + 1 < args.Length && !args[i + 1].StartsWith("--", StringComparison.Ordinal))
            {
                values[arg] = args[i + 1];
                i++;
            }
            else
            {
                flags.Add(arg);
            }
        }

        var currentDir = Directory.GetCurrentDirectory();
        var ollamaPort = Environment.GetEnvironmentVariable("OLLAMA_PORT") ?? "11435";
        var defaultEmbeddingsBaseUrl = Environment.GetEnvironmentVariable("EMBEDDINGS_BASE_URL")
            ?? $"http://localhost:{ollamaPort}/v1";
        var defaultEmbeddingsModel = Environment.GetEnvironmentVariable("EMBEDDING_MODEL")
            ?? Environment.GetEnvironmentVariable("OLLAMA_MODEL")
            ?? "nomic-embed-text";

        var stateFile = values.GetValueOrDefault("--state-file")
            ?? Path.Combine(currentDir, ".vaultrag", "ingest-state.json");

        return new IngestOptions(
            VaultPath: values.GetValueOrDefault("--vault") ?? string.Empty,
            Collection: values.GetValueOrDefault("--collection") ?? "vaultrag_notes",
            QdrantUrl: values.GetValueOrDefault("--qdrant-url") ?? "http://localhost:6334",
            QdrantApiKey: Environment.GetEnvironmentVariable("QDRANT_API_KEY"),
            EmbeddingsBaseUrl: values.GetValueOrDefault("--embeddings-base-url") ?? defaultEmbeddingsBaseUrl,
            EmbeddingsModel: values.GetValueOrDefault("--embeddings-model") ?? defaultEmbeddingsModel,
            ApiKey: Environment.GetEnvironmentVariable("OPENAI_COMPAT_API_KEY"),
            MaxTokensPerChunk: ParseInt(values.GetValueOrDefault("--max-tokens"), 120),
            OverlapTokens: ParseInt(values.GetValueOrDefault("--overlap-tokens"), 25),
            EmbeddingBatchSize: ParseInt(values.GetValueOrDefault("--batch-size"), 16),
            StateFilePath: stateFile,
            ForceReindex: flags.Contains("--force-reindex"),
            ShowHelp: flags.Contains("--help"),
            ExcludedFolders: [".obsidian", ".trash"]);
    }

    private static int ParseInt(string? input, int fallback)
        => int.TryParse(input, out var value) && value > 0 ? value : fallback;
}

internal sealed class OpenAiCompatEmbeddingsClient
{
    private readonly HttpClient _httpClient;
    private readonly Uri _embeddingsUri;
    private readonly string _model;
    private readonly string? _apiKey;

    public OpenAiCompatEmbeddingsClient(HttpClient httpClient, Uri baseUrl, string model, string? apiKey)
    {
        _httpClient = httpClient;
        _embeddingsUri = BuildEmbeddingsUri(baseUrl);
        _model = model;
        _apiKey = apiKey;
    }

    private static Uri BuildEmbeddingsUri(Uri baseUrl)
    {
        var raw = baseUrl.ToString().TrimEnd('/');

        if (raw.EndsWith("/embeddings", StringComparison.OrdinalIgnoreCase))
        {
            return new Uri(raw, UriKind.Absolute);
        }

        if (raw.EndsWith("/v1", StringComparison.OrdinalIgnoreCase))
        {
            return new Uri($"{raw}/embeddings", UriKind.Absolute);
        }

        return new Uri($"{raw}/v1/embeddings", UriKind.Absolute);
    }

    public async Task<IReadOnlyList<float[]>> EmbedManyAsync(IReadOnlyList<string> inputs, int batchSize, CancellationToken ct)
    {
        var all = new List<float[]>(inputs.Count);
        for (var i = 0; i < inputs.Count; i += batchSize)
        {
            var batch = inputs.Skip(i).Take(batchSize).ToArray();

            try
            {
                var embeddings = await EmbedBatchAsync(batch, ct);
                all.AddRange(embeddings);
            }
            catch (EmbeddingApiException ex) when (batch.Length > 1 && ex.StatusCode == System.Net.HttpStatusCode.BadRequest)
            {
                foreach (var item in batch)
                {
                    all.Add(await EmbedSingleWithContextFallbackAsync(item, ct));
                }
            }
            catch (EmbeddingApiException ex) when (batch.Length == 1 && IsContextLengthError(ex))
            {
                all.Add(await EmbedSingleWithContextFallbackAsync(batch[0], ct));
            }
        }
        return all;
    }

    private async Task<float[]> EmbedSingleWithContextFallbackAsync(string input, CancellationToken ct)
    {
        var words = Regex.Matches(input, @"\S+").Select(m => m.Value).ToArray();
        var maxWords = words.Length;

        while (true)
        {
            var attempt = maxWords == words.Length
                ? input
                : string.Join(' ', words.Take(maxWords));

            try
            {
                var single = await EmbedBatchAsync([attempt], ct);
                return single[0];
            }
            catch (EmbeddingApiException ex) when (IsContextLengthError(ex) && maxWords > 32)
            {
                maxWords = Math.Max(32, maxWords / 2);
            }
        }
    }

    private static bool IsContextLengthError(EmbeddingApiException ex)
        => ex.StatusCode == System.Net.HttpStatusCode.BadRequest &&
           ex.Body.Contains("context length", StringComparison.OrdinalIgnoreCase);

    private async Task<IReadOnlyList<float[]>> EmbedBatchAsync(string[] inputs, CancellationToken ct)
    {
        using var request = new HttpRequestMessage(HttpMethod.Post, _embeddingsUri);
        if (!string.IsNullOrWhiteSpace(_apiKey))
        {
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", _apiKey);
        }

        request.Content = JsonContent.Create(new EmbeddingsRequest(_model, inputs));
        using var response = await _httpClient.SendAsync(request, ct);
        if (!response.IsSuccessStatusCode)
        {
            var errorBody = await response.Content.ReadAsStringAsync(ct);
            throw new EmbeddingApiException(response.StatusCode, errorBody);
        }

        var payload = await response.Content.ReadFromJsonAsync<EmbeddingsResponse>(cancellationToken: ct);
        if (payload?.Data is null || payload.Data.Length == 0)
        {
            throw new InvalidOperationException("Embeddings API returned no vectors.");
        }

        return payload.Data
            .OrderBy(item => item.Index)
            .Select(item => item.Embedding)
            .ToArray();
    }

    private sealed record EmbeddingsRequest(
        [property: JsonPropertyName("model")] string Model,
        [property: JsonPropertyName("input")] string[] Input);

    private sealed record EmbeddingsResponse(
        [property: JsonPropertyName("data")] EmbeddingItem[] Data);

    private sealed record EmbeddingItem(
        [property: JsonPropertyName("index")] int Index,
        [property: JsonPropertyName("embedding")] float[] Embedding);
}


internal sealed class EmbeddingApiException(System.Net.HttpStatusCode statusCode, string body)
    : Exception($"Embeddings API error {(int)statusCode} ({statusCode}): {Trim(body, 1200)}")
{
    public System.Net.HttpStatusCode StatusCode { get; } = statusCode;
    public string Body { get; } = body;

    private static string Trim(string value, int maxLen)
        => string.IsNullOrEmpty(value) || value.Length <= maxLen
            ? value
            : value[..maxLen] + "...";
}
internal static class VaultLoader
{
    private static readonly Regex FrontmatterRegex = new(
        @"\A---\s*\r?\n(?<yaml>[\s\S]*?)\r?\n---\s*\r?\n",
        RegexOptions.Compiled);

    private static readonly Regex WikiLinkRegex = new(
        @"\[\[(?<target>[^\]|#]+)(#[^\]|]+)?(\|(?<alias>[^\]]+))?\]\]",
        RegexOptions.Compiled);

    public static IEnumerable<string> EnumerateMarkdownFiles(string vaultRoot, IReadOnlyList<string> excludedFolderNames)
    {
        var excluded = new HashSet<string>(excludedFolderNames, StringComparer.OrdinalIgnoreCase);
        foreach (var path in Directory.EnumerateFiles(vaultRoot, "*.md", SearchOption.AllDirectories))
        {
            var dir = new DirectoryInfo(Path.GetDirectoryName(path)!);
            if (AncestorsAndSelf(dir).Any(d => excluded.Contains(d.Name)))
            {
                continue;
            }

            yield return path;
        }
    }

    public static NoteDocument LoadNote(string vaultRoot, string fullPath)
    {
        var markdown = File.ReadAllText(fullPath, Encoding.UTF8);
        var (frontmatter, body) = ExtractFrontmatter(markdown);

        var title = frontmatter.TryGetValue("title", out var titleValue) && !string.IsNullOrWhiteSpace(titleValue)
            ? titleValue
            : Path.GetFileNameWithoutExtension(fullPath);

        body = WikiLinkRegex.Replace(body, match =>
        {
            var alias = match.Groups["alias"].Value;
            if (!string.IsNullOrWhiteSpace(alias))
            {
                return alias.Trim();
            }

            return match.Groups["target"].Value.Trim();
        });

        return new NoteDocument(
            SourcePath: Path.GetRelativePath(vaultRoot, fullPath).Replace("\\", "/"),
            Title: title,
            Frontmatter: frontmatter,
            MarkdownBody: body);
    }

    private static (Dictionary<string, string> Frontmatter, string Body) ExtractFrontmatter(string markdown)
    {
        var frontmatter = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var match = FrontmatterRegex.Match(markdown);
        if (!match.Success)
        {
            return (frontmatter, markdown);
        }

        foreach (var line in match.Groups["yaml"].Value.Split(["\r\n", "\n"], StringSplitOptions.None))
        {
            var separator = line.IndexOf(':');
            if (separator <= 0)
            {
                continue;
            }

            frontmatter[line[..separator].Trim()] = line[(separator + 1)..].Trim();
        }

        return (frontmatter, markdown[match.Length..]);
    }

    private static IEnumerable<DirectoryInfo> AncestorsAndSelf(DirectoryInfo start)
    {
        for (var current = start; current is not null; current = current.Parent)
        {
            yield return current;
        }
    }
}

internal sealed record NoteDocument(
    string SourcePath,
    string Title,
    IReadOnlyDictionary<string, string> Frontmatter,
    string MarkdownBody);

internal static class Chunker
{
    public static IReadOnlyList<string> ChunkMarkdown(string markdown, int maxTokensPerChunk, int overlapTokens)
    {
        var blocks = BuildBlocks(markdown);
        if (blocks.Count == 0)
        {
            return [];
        }

        var chunks = new List<string>();
        var current = new StringBuilder();
        var currentTokens = 0;

        foreach (var block in blocks)
        {
            var blockTokens = ApproxTokenCount(block);
            if (blockTokens > maxTokensPerChunk)
            {
                foreach (var subBlock in SplitLongBlock(block, maxTokensPerChunk))
                {
                    AppendBlock(subBlock);
                }
                continue;
            }

            AppendBlock(block);
        }

        Flush();
        return chunks;

        void AppendBlock(string block)
        {
            var tokens = ApproxTokenCount(block);
            if (currentTokens + tokens > maxTokensPerChunk && current.Length > 0)
            {
                Flush();
            }

            if (current.Length > 0)
            {
                current.AppendLine();
                current.AppendLine();
            }

            current.Append(block);
            currentTokens += tokens;
        }

        void Flush()
        {
            if (current.Length == 0)
            {
                return;
            }

            var value = current.ToString().Trim();
            if (value.Length > 0)
            {
                chunks.Add(value);
            }

            var overlapSeed = TailWords(value, overlapTokens);
            current.Clear();
            currentTokens = 0;

            if (overlapSeed.Length > 0)
            {
                current.Append(overlapSeed);
                currentTokens = ApproxTokenCount(overlapSeed);
            }
        }
    }

    private static List<string> BuildBlocks(string markdown)
    {
        var normalized = markdown.Replace("\r\n", "\n");
        var pieces = normalized.Split("\n\n", StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        return pieces.Where(p => !string.IsNullOrWhiteSpace(p)).ToList();
    }

    private static IEnumerable<string> SplitLongBlock(string block, int maxTokens)
    {
        var parts = Regex.Split(block, @"(?<=[\.\!\?\n])\s+")
            .Where(p => !string.IsNullOrWhiteSpace(p))
            .ToArray();

        var current = new StringBuilder();
        var tokenCount = 0;

        foreach (var part in parts)
        {
            var tokens = ApproxTokenCount(part);
            if (tokens > maxTokens)
            {
                if (current.Length > 0)
                {
                    yield return current.ToString().Trim();
                    current.Clear();
                    tokenCount = 0;
                }

                foreach (var hardSplit in SplitByWordCount(part, maxTokens))
                {
                    yield return hardSplit;
                }

                continue;
            }

            if (tokenCount + tokens > maxTokens && current.Length > 0)
            {
                yield return current.ToString().Trim();
                current.Clear();
                tokenCount = 0;
            }

            if (current.Length > 0)
            {
                current.Append(' ');
            }
            current.Append(part.Trim());
            tokenCount += tokens;
        }

        if (current.Length > 0)
        {
            yield return current.ToString().Trim();
        }
    }

    private static IEnumerable<string> SplitByWordCount(string text, int maxWords)
    {
        var words = Regex.Matches(text, @"\S+").Select(m => m.Value).ToArray();
        for (var i = 0; i < words.Length; i += maxWords)
        {
            yield return string.Join(' ', words.Skip(i).Take(maxWords));
        }
    }

    private static int ApproxTokenCount(string value)
        => Math.Max(1, Regex.Matches(value, @"\S+").Count);

    private static string TailWords(string value, int count)
    {
        if (count <= 0)
        {
            return string.Empty;
        }

        var words = Regex.Matches(value, @"\S+").Select(m => m.Value).ToList();
        if (words.Count <= count)
        {
            return value;
        }

        return string.Join(' ', words.Skip(words.Count - count));
    }
}

internal static class DeterministicIds
{
    public static Guid From(string sourcePath, int chunkIndex)
    {
        var input = Encoding.UTF8.GetBytes($"{sourcePath}:{chunkIndex}");
        var hash = SHA256.HashData(input);
        var guidBytes = new byte[16];
        Array.Copy(hash, guidBytes, guidBytes.Length);
        return new Guid(guidBytes);
    }
}

internal static class FileHasher
{
    public static string Sha256(string path)
    {
        using var stream = File.OpenRead(path);
        var hash = SHA256.HashData(stream);
        return Convert.ToHexString(hash);
    }
}

internal sealed class IngestState
{
    public Dictionary<string, IndexedFileState> Files { get; init; } = new(StringComparer.OrdinalIgnoreCase);
}

internal sealed record IndexedFileState(string ContentHash, List<Guid> PointIds);

internal static class IngestStateStore
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = true
    };

    public static async Task<IngestState> LoadAsync(string path)
    {
        if (!File.Exists(path))
        {
            return new IngestState();
        }

        await using var stream = File.OpenRead(path);
        var state = await JsonSerializer.DeserializeAsync<IngestState>(stream, JsonOptions);
        return state ?? new IngestState();
    }

    public static async Task SaveAsync(string path, IngestState state)
    {
        await using var stream = File.Create(path);
        await JsonSerializer.SerializeAsync(stream, state, JsonOptions);
    }
}

