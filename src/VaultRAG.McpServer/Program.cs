using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using DotNetEnv;
using Qdrant.Client;
using Qdrant.Client.Grpc;

McpLog.Info("Process starting.");
LoadDotEnvFromCurrentOrParents();

var options = ServerOptions.FromEnvironment();
McpLog.Info($"Options loaded. ServerName={options.ServerName}, QdrantCollection={options.QdrantCollection}, EmbeddingsBaseUrl={options.EmbeddingsBaseUrl}");
using var httpClient = new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
var embeddingsClient = new OpenAiCompatEmbeddingsClient(
    httpClient,
    new Uri(options.EmbeddingsBaseUrl, UriKind.Absolute),
    options.EmbeddingsModel,
    options.OpenAiCompatApiKey);

var qdrantClient = new QdrantClient(
    new Uri(options.QdrantUrl, UriKind.Absolute),
    apiKey: string.IsNullOrWhiteSpace(options.QdrantApiKey) ? null : options.QdrantApiKey);

var service = new RetrievalService(qdrantClient, embeddingsClient, options.QdrantCollection);
var server = new McpServer(service, options);
await server.RunAsync(CancellationToken.None);

static void LoadDotEnvFromCurrentOrParents()
{
    var dir = new DirectoryInfo(Directory.GetCurrentDirectory());
    while (dir is not null)
    {
        var envPath = Path.Combine(dir.FullName, ".env");
        if (File.Exists(envPath))
        {
            Env.Load(envPath);
            McpLog.Info($"Loaded .env from '{envPath}'.");
            return;
        }

        dir = dir.Parent;
    }

    McpLog.Info("No .env found in current directory or parent directories.");
}

internal sealed record ServerOptions(
    string ServerName,
    string ServerVersion,
    string QdrantUrl,
    string QdrantCollection,
    string? QdrantApiKey,
    string EmbeddingsBaseUrl,
    string EmbeddingsModel,
    string? OpenAiCompatApiKey)
{
    public static ServerOptions FromEnvironment()
    {
        var ollamaPort = Environment.GetEnvironmentVariable("OLLAMA_PORT") ?? "11435";

        return new ServerOptions(
            ServerName: Environment.GetEnvironmentVariable("MCP_SERVER_NAME") ?? "VaultRAG.McpServer",
            ServerVersion: Environment.GetEnvironmentVariable("MCP_SERVER_VERSION") ?? "0.1.0",
            QdrantUrl: Environment.GetEnvironmentVariable("QDRANT_GRPC_URL") ?? "http://localhost:6334",
            QdrantCollection: Environment.GetEnvironmentVariable("QDRANT_COLLECTION") ?? "vaultrag_notes",
            QdrantApiKey: Environment.GetEnvironmentVariable("QDRANT_API_KEY"),
            EmbeddingsBaseUrl: Environment.GetEnvironmentVariable("EMBEDDINGS_BASE_URL") ?? $"http://localhost:{ollamaPort}/v1",
            EmbeddingsModel: Environment.GetEnvironmentVariable("EMBEDDING_MODEL") ?? "nomic-embed-text",
            OpenAiCompatApiKey: Environment.GetEnvironmentVariable("OPENAI_COMPAT_API_KEY"));
    }
}

internal sealed class McpServer
{
    private enum MessageFraming
    {
        ContentLength,
        NewlineJson,
    }

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    private readonly RetrievalService _service;
    private readonly ServerOptions _options;
    private readonly Stream _stdin;
    private readonly Stream _stdout;
    private MessageFraming _framing = MessageFraming.ContentLength;

    public McpServer(RetrievalService service, ServerOptions options)
    {
        _service = service;
        _options = options;
        _stdin = Console.OpenStandardInput();
        _stdout = Console.OpenStandardOutput();
        McpLog.Info("McpServer initialized.");
    }

    public async Task RunAsync(CancellationToken ct)
    {
        McpLog.Info("RunAsync started.");
        while (!ct.IsCancellationRequested)
        {
            var message = await ReadMessageAsync(_stdin, ct);
            var json = message.Json;
            if (json is null)
            {
                McpLog.Info("ReadMessageAsync returned null. Exiting server loop.");
                return;
            }
            _framing = message.Framing;

            JsonObject? request;
            try
            {
                request = JsonNode.Parse(json) as JsonObject;
            }
            catch (Exception ex)
            {
                McpLog.Error($"JSON parse error: {ex.Message}");
                await WriteErrorAsync(null, -32700, "Parse error", ct);
                continue;
            }

            if (request is null)
            {
                await WriteErrorAsync(null, -32600, "Invalid Request", ct);
                continue;
            }

            var method = request["method"]?.GetValue<string>();
            var idNode = request["id"]?.DeepClone();
            McpLog.Info($"Received method='{method ?? "<null>"}'.");

            if (string.IsNullOrWhiteSpace(method))
            {
                if (idNode is not null)
                {
                    await WriteErrorAsync(idNode, -32600, "Invalid Request", ct);
                }
                continue;
            }

            try
            {
                var result = await HandleMethodAsync(method, request["params"] as JsonObject, ct);
                if (idNode is not null)
                {
                    await WriteResultAsync(idNode, result, ct);
                }
            }
            catch (ToolCallException ex)
            {
                McpLog.Error($"ToolCallException code={ex.Code}: {ex.Message}");
                if (idNode is not null)
                {
                    var toolError = new
                    {
                        content = new[] { new { type = "text", text = ex.Message } },
                        isError = true,
                    };

                    if (method == "tools/call")
                    {
                        await WriteResultAsync(idNode, toolError, ct);
                    }
                    else
                    {
                        await WriteErrorAsync(idNode, ex.Code, ex.Message, ct);
                    }
                }
            }
            catch (Exception ex)
            {
                McpLog.Error($"Unhandled exception in RunAsync: {ex}");
                if (idNode is not null)
                {
                    await WriteErrorAsync(idNode, -32000, ex.Message, ct);
                }
            }
        }
    }

    private async Task<object> HandleMethodAsync(string method, JsonObject? @params, CancellationToken ct)
    {
        McpLog.Info($"Handling method='{method}'.");
        return method switch
        {
            "initialize" => HandleInitialize(),
            "notifications/initialized" => new { },
            "ping" => new { },
            "tools/list" => HandleToolsList(),
            "tools/call" => await HandleToolCallAsync(@params, ct),
            _ => throw new ToolCallException(-32601, $"Method not found: {method}"),
        };
    }

    private object HandleInitialize()
    {
        return new
        {
            protocolVersion = "2024-11-05",
            capabilities = new
            {
                tools = new
                {
                    listChanged = false,
                }
            },
            serverInfo = new
            {
                name = _options.ServerName,
                version = _options.ServerVersion,
            }
        };
    }

    private object HandleToolsList()
    {
        return new
        {
            tools = new object[]
            {
                new
                {
                    name = "search_notes",
                    description = "Semantic search over indexed vault chunks in Qdrant.",
                    inputSchema = new
                    {
                        type = "object",
                        properties = new Dictionary<string, object>
                        {
                            ["query"] = new { type = "string", description = "Natural language query." },
                            ["topK"] = new { type = "integer", minimum = 1, maximum = 50, description = "Number of results (default 5)." },
                            ["sourcePathPrefix"] = new { type = "string", description = "Optional source path prefix filter (applied client-side)." },
                        },
                        required = new[] { "query" },
                    }
                },
                new
                {
                    name = "get_note_chunks",
                    description = "Return chunks for a specific source note path.",
                    inputSchema = new
                    {
                        type = "object",
                        properties = new Dictionary<string, object>
                        {
                            ["sourcePath"] = new { type = "string", description = "Exact source_path value stored in payload." },
                            ["maxChunks"] = new { type = "integer", minimum = 1, maximum = 500, description = "Maximum chunks to return (default 50)." },
                        },
                        required = new[] { "sourcePath" },
                    }
                },
                new
                {
                    name = "list_sources",
                    description = "List unique source files currently indexed in Qdrant.",
                    inputSchema = new
                    {
                        type = "object",
                        properties = new Dictionary<string, object>
                        {
                            ["query"] = new { type = "string", description = "Optional substring filter by source_path/title." },
                            ["limit"] = new { type = "integer", minimum = 1, maximum = 1000, description = "Maximum sources to return (default 100)." },
                        },
                        required = Array.Empty<string>(),
                    }
                },
                new
                {
                    name = "health",
                    description = "Check embeddings endpoint and Qdrant collection availability.",
                    inputSchema = new
                    {
                        type = "object",
                        properties = new Dictionary<string, object>(),
                        required = Array.Empty<string>(),
                    }
                }
            }
        };
    }

    private async Task<object> HandleToolCallAsync(JsonObject? @params, CancellationToken ct)
    {
        if (@params is null)
        {
            throw new ToolCallException(-32602, "Missing params for tools/call.");
        }

        var name = @params["name"]?.GetValue<string>();
        var args = @params["arguments"] as JsonObject ?? new JsonObject();

        if (string.IsNullOrWhiteSpace(name))
        {
            throw new ToolCallException(-32602, "Missing tool name.");
        }

        return name switch
        {
            "search_notes" => await HandleSearchNotesToolAsync(args, ct),
            "get_note_chunks" => await HandleGetNoteChunksToolAsync(args, ct),
            "list_sources" => await HandleListSourcesToolAsync(args, ct),
            "health" => await HandleHealthToolAsync(ct),
            _ => throw new ToolCallException(-32602, $"Unknown tool: {name}"),
        };
    }

    private async Task<object> HandleSearchNotesToolAsync(JsonObject args, CancellationToken ct)
    {
        var query = args["query"]?.GetValue<string>()?.Trim();
        if (string.IsNullOrWhiteSpace(query))
        {
            throw new ToolCallException(-32602, "'query' is required.");
        }

        var topK = Math.Clamp(args["topK"]?.GetValue<int>() ?? 5, 1, 50);
        var sourcePathPrefix = args["sourcePathPrefix"]?.GetValue<string>()?.Trim();

        var results = await _service.SearchNotesAsync(query, topK, sourcePathPrefix, ct);
        var payload = new
        {
            query,
            total = results.Count,
            results
        };

        return ToolSuccess(payload);
    }

    private async Task<object> HandleGetNoteChunksToolAsync(JsonObject args, CancellationToken ct)
    {
        var sourcePath = args["sourcePath"]?.GetValue<string>()?.Trim();
        if (string.IsNullOrWhiteSpace(sourcePath))
        {
            throw new ToolCallException(-32602, "'sourcePath' is required.");
        }

        var maxChunks = Math.Clamp(args["maxChunks"]?.GetValue<int>() ?? 50, 1, 500);
        var chunks = await _service.GetNoteChunksAsync(sourcePath, maxChunks, ct);

        var payload = new
        {
            sourcePath,
            total = chunks.Count,
            chunks
        };

        return ToolSuccess(payload);
    }

    private async Task<object> HandleListSourcesToolAsync(JsonObject args, CancellationToken ct)
    {
        var query = args["query"]?.GetValue<string>()?.Trim();
        var limit = Math.Clamp(args["limit"]?.GetValue<int>() ?? 100, 1, 1000);

        var sources = await _service.ListSourcesAsync(query, limit, ct);
        var payload = new
        {
            query,
            total = sources.Count,
            sources
        };

        return ToolSuccess(payload);
    }

    private async Task<object> HandleHealthToolAsync(CancellationToken ct)
    {
        var status = await _service.HealthAsync(ct);
        return ToolSuccess(status);
    }

    private static object ToolSuccess(object structured)
        => new
        {
            content = new[]
            {
                new
                {
                    type = "text",
                    text = JsonSerializer.Serialize(structured, JsonOptions)
                }
            },
            structuredContent = structured,
            isError = false,
        };

    private async Task WriteResultAsync(JsonNode id, object result, CancellationToken ct)
    {
        var node = new JsonObject
        {
            ["jsonrpc"] = "2.0",
            ["id"] = id,
            ["result"] = JsonSerializer.SerializeToNode(result, JsonOptions),
        };

        await WriteMessageAsync(_stdout, node.ToJsonString(JsonOptions), ct);
    }

    private async Task WriteErrorAsync(JsonNode? id, int code, string message, CancellationToken ct)
    {
        var node = new JsonObject
        {
            ["jsonrpc"] = "2.0",
            ["id"] = id,
            ["error"] = new JsonObject
            {
                ["code"] = code,
                ["message"] = message,
            }
        };

        await WriteMessageAsync(_stdout, node.ToJsonString(JsonOptions), ct);
    }

    private static async Task<(string? Json, MessageFraming Framing)> ReadMessageAsync(Stream input, CancellationToken ct)
    {
        var buffer = new byte[1];
        var firstRead = await input.ReadAsync(buffer, ct);
        if (firstRead == 0)
        {
            return (null, MessageFraming.ContentLength);
        }

        var firstByte = buffer[0];
        if (firstByte == (byte)'{' || firstByte == (byte)'[')
        {
            var lineBytes = new List<byte> { firstByte };
            while (true)
            {
                var read = await input.ReadAsync(buffer, ct);
                if (read == 0)
                {
                    break;
                }

                lineBytes.Add(buffer[0]);
                if (buffer[0] == (byte)'\n')
                {
                    break;
                }
            }

            var jsonLine = Encoding.UTF8.GetString(lineBytes.ToArray()).Trim();
            if (string.IsNullOrWhiteSpace(jsonLine))
            {
                return (null, MessageFraming.NewlineJson);
            }

            McpLog.Info("Read newline-delimited JSON message.");
            return (jsonLine, MessageFraming.NewlineJson);
        }

        var headerBytes = new List<byte> { firstByte };

        while (true)
        {
            var read = await input.ReadAsync(buffer, ct);
            if (read == 0)
            {
                return (null, MessageFraming.ContentLength);
            }

            headerBytes.Add(buffer[0]);
            var count = headerBytes.Count;
            var hasCrLfTerminator = count >= 4 &&
                headerBytes[count - 4] == (byte)'\r' &&
                headerBytes[count - 3] == (byte)'\n' &&
                headerBytes[count - 2] == (byte)'\r' &&
                headerBytes[count - 1] == (byte)'\n';
            var hasLfTerminator = count >= 2 &&
                headerBytes[count - 2] == (byte)'\n' &&
                headerBytes[count - 1] == (byte)'\n';

            if (hasCrLfTerminator || hasLfTerminator)
            {
                break;
            }
        }

        var headerText = Encoding.ASCII.GetString(headerBytes.ToArray());
        var lines = headerText
            .Replace("\r\n", "\n", StringComparison.Ordinal)
            .Split('\n', StringSplitOptions.RemoveEmptyEntries);
        McpLog.Info($"Header read: '{SanitizeHeader(headerText)}'");

        var contentLength = 0;
        foreach (var line in lines)
        {
            if (line.StartsWith("Content-Length:", StringComparison.OrdinalIgnoreCase))
            {
                var value = line["Content-Length:".Length..].Trim();
                if (!int.TryParse(value, out contentLength))
                {
                    McpLog.Error($"Invalid Content-Length value '{value}'.");
                    throw new IOException("Invalid Content-Length header.");
                }
                break;
            }
        }

        if (contentLength <= 0)
        {
            McpLog.Error("Content-Length missing or <= 0.");
            return (null, MessageFraming.ContentLength);
        }
        McpLog.Info($"Content-Length={contentLength}");

        var payload = new byte[contentLength];
        var offset = 0;
        while (offset < contentLength)
        {
            var read = await input.ReadAsync(payload.AsMemory(offset, contentLength - offset), ct);
            if (read == 0)
            {
                throw new IOException("Unexpected end of stream while reading message body.");
            }

            offset += read;
        }

        return (Encoding.UTF8.GetString(payload), MessageFraming.ContentLength);
    }

    private async Task WriteMessageAsync(Stream output, string json, CancellationToken ct)
    {
        var payload = Encoding.UTF8.GetBytes(json);
        if (_framing == MessageFraming.NewlineJson)
        {
            var newlinePayload = Encoding.UTF8.GetBytes(json + "\n");
            await output.WriteAsync(newlinePayload, ct);
            await output.FlushAsync(ct);
            McpLog.Info($"Wrote newline-delimited JSON message with length={newlinePayload.Length}");
            return;
        }

        var header = Encoding.ASCII.GetBytes($"Content-Length: {payload.Length}\r\n\r\n");

        await output.WriteAsync(header, ct);
        await output.WriteAsync(payload, ct);
        await output.FlushAsync(ct);
        McpLog.Info($"Wrote message with Content-Length={payload.Length}");
    }

    private static string SanitizeHeader(string header)
        => header.Replace("\r", "\\r", StringComparison.Ordinal).Replace("\n", "\\n", StringComparison.Ordinal);
}

internal static class McpLog
{
    private static readonly object Sync = new();
    private static readonly string LogPath = ResolveLogPath();

    public static void Info(string message) => Write("INFO", message);
    public static void Error(string message) => Write("ERROR", message);

    private static void Write(string level, string message)
    {
        try
        {
            var line = $"{DateTime.UtcNow:O} [{level}] {message}";
            lock (Sync)
            {
                File.AppendAllText(LogPath, line + Environment.NewLine, Encoding.UTF8);
            }
        }
        catch
        {
            // Never fail server startup due to logging.
        }
    }

    private static string ResolveLogPath()
    {
        var configured = Environment.GetEnvironmentVariable("MCP_SERVER_LOG_PATH");
        if (!string.IsNullOrWhiteSpace(configured))
        {
            return configured;
        }

        return Path.Combine(AppContext.BaseDirectory, "mcp-server.log");
    }
}

internal sealed class RetrievalService
{
    private readonly QdrantClient _qdrant;
    private readonly OpenAiCompatEmbeddingsClient _embeddings;
    private readonly string _collection;

    public RetrievalService(QdrantClient qdrant, OpenAiCompatEmbeddingsClient embeddings, string collection)
    {
        _qdrant = qdrant;
        _embeddings = embeddings;
        _collection = collection;
    }

    public async Task<List<SearchResultItem>> SearchNotesAsync(string query, int topK, string? sourcePathPrefix, CancellationToken ct)
    {
        var embedding = await _embeddings.EmbedAsync(query, ct);
        var candidates = await _qdrant.SearchAsync(_collection, embedding, limit: (ulong)Math.Max(topK * 5, topK), cancellationToken: ct);

        var filtered = candidates
            .Select(c => new SearchResultItem(
                Score: c.Score,
                SourcePath: Payload.ReadString(c.Payload, "source_path"),
                Title: Payload.ReadString(c.Payload, "title"),
                ChunkIndex: Payload.ReadInt(c.Payload, "chunk_index"),
                Text: Payload.ReadString(c.Payload, "text")))
            .Where(item => string.IsNullOrWhiteSpace(sourcePathPrefix) || item.SourcePath.StartsWith(sourcePathPrefix, StringComparison.OrdinalIgnoreCase))
            .OrderByDescending(item => item.Score)
            .Take(topK)
            .ToList();

        return filtered;
    }

    public async Task<List<ChunkItem>> GetNoteChunksAsync(string sourcePath, int maxChunks, CancellationToken ct)
    {
        var filter = new Filter();
        filter.Must.Add(Conditions.MatchKeyword("source_path", sourcePath));

        var page = await _qdrant.ScrollAsync(
            collectionName: _collection,
            filter: filter,
            limit: (uint)maxChunks,
            payloadSelector: true,
            vectorsSelector: false,
            cancellationToken: ct);

        var chunks = page.Result
            .Select(point => new ChunkItem(
                ChunkIndex: Payload.ReadInt(point.Payload, "chunk_index"),
                Text: Payload.ReadString(point.Payload, "text"),
                Title: Payload.ReadString(point.Payload, "title"),
                SourcePath: Payload.ReadString(point.Payload, "source_path")))
            .OrderBy(c => c.ChunkIndex)
            .Take(maxChunks)
            .ToList();

        return chunks;
    }

    public async Task<List<SourceItem>> ListSourcesAsync(string? query, int limit, CancellationToken ct)
    {
        var sources = new Dictionary<string, SourceItem>(StringComparer.OrdinalIgnoreCase);
        PointId? offset = null;

        while (sources.Count < limit)
        {
            var page = await _qdrant.ScrollAsync(
                collectionName: _collection,
                limit: 256,
                offset: offset,
                payloadSelector: true,
                vectorsSelector: false,
                cancellationToken: ct);

            if (page.Result.Count == 0)
            {
                break;
            }

            foreach (var point in page.Result)
            {
                var sourcePath = Payload.ReadString(point.Payload, "source_path");
                if (string.IsNullOrWhiteSpace(sourcePath))
                {
                    continue;
                }

                var title = Payload.ReadString(point.Payload, "title");

                if (!sources.TryGetValue(sourcePath, out var current))
                {
                    current = new SourceItem(sourcePath, title, 0);
                }

                sources[sourcePath] = current with { ChunkCount = current.ChunkCount + 1 };
            }

            offset = page.NextPageOffset;
            if (offset is null)
            {
                break;
            }
        }

        var queryText = query?.Trim();
        var values = sources.Values.AsEnumerable();

        if (!string.IsNullOrWhiteSpace(queryText))
        {
            values = values.Where(s =>
                s.SourcePath.Contains(queryText, StringComparison.OrdinalIgnoreCase) ||
                s.Title.Contains(queryText, StringComparison.OrdinalIgnoreCase));
        }

        return values
            .OrderBy(s => s.SourcePath, StringComparer.OrdinalIgnoreCase)
            .Take(limit)
            .ToList();
    }

    public async Task<HealthItem> HealthAsync(CancellationToken ct)
    {
        var qdrantCollectionExists = await _qdrant.CollectionExistsAsync(_collection, ct);
        var count = qdrantCollectionExists
            ? await _qdrant.CountAsync(_collection, exact: true, cancellationToken: ct)
            : 0;

        var embeddingSize = 0;
        var embeddingOk = false;
        string? embeddingError = null;

        try
        {
            var sample = await _embeddings.EmbedAsync("health-check", ct);
            embeddingSize = sample.Length;
            embeddingOk = embeddingSize > 0;
        }
        catch (Exception ex)
        {
            embeddingError = ex.Message;
        }

        return new HealthItem(
            Status: qdrantCollectionExists && embeddingOk ? "ok" : "degraded",
            QdrantCollectionExists: qdrantCollectionExists,
            IndexedPoints: count,
            EmbeddingsOk: embeddingOk,
            EmbeddingVectorSize: embeddingSize,
            EmbeddingsError: embeddingError);
    }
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

    public async Task<float[]> EmbedAsync(string input, CancellationToken ct)
    {
        using var request = new HttpRequestMessage(HttpMethod.Post, _embeddingsUri);
        if (!string.IsNullOrWhiteSpace(_apiKey))
        {
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", _apiKey);
        }

        request.Content = JsonContent.Create(new EmbeddingsRequest(_model, [input]));
        using var response = await _httpClient.SendAsync(request, ct);
        if (!response.IsSuccessStatusCode)
        {
            var body = await response.Content.ReadAsStringAsync(ct);
            throw new InvalidOperationException($"Embeddings API error {(int)response.StatusCode}: {body}");
        }

        var payload = await response.Content.ReadFromJsonAsync<EmbeddingsResponse>(cancellationToken: ct);
        if (payload?.Data is null || payload.Data.Length == 0)
        {
            throw new InvalidOperationException("Embeddings API returned no vectors.");
        }

        return payload.Data.OrderBy(d => d.Index).First().Embedding;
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

    private sealed record EmbeddingsRequest(
        [property: JsonPropertyName("model")] string Model,
        [property: JsonPropertyName("input")] string[] Input);

    private sealed record EmbeddingsResponse(
        [property: JsonPropertyName("data")] EmbeddingItem[] Data);

    private sealed record EmbeddingItem(
        [property: JsonPropertyName("index")] int Index,
        [property: JsonPropertyName("embedding")] float[] Embedding);
}

internal static class Payload
{
    public static string ReadString(IDictionary<string, Value> payload, string key)
    {
        if (!payload.TryGetValue(key, out var value))
        {
            return string.Empty;
        }

        return value.KindCase switch
        {
            Value.KindOneofCase.StringValue => value.StringValue,
            Value.KindOneofCase.IntegerValue => value.IntegerValue.ToString(),
            Value.KindOneofCase.BoolValue => value.BoolValue.ToString(),
            Value.KindOneofCase.DoubleValue => value.DoubleValue.ToString("G"),
            _ => string.Empty,
        };
    }

    public static int ReadInt(IDictionary<string, Value> payload, string key)
    {
        if (!payload.TryGetValue(key, out var value))
        {
            return 0;
        }

        return value.KindCase switch
        {
            Value.KindOneofCase.IntegerValue => (int)value.IntegerValue,
            Value.KindOneofCase.StringValue when int.TryParse(value.StringValue, out var i) => i,
            _ => 0,
        };
    }
}

internal sealed class ToolCallException(int code, string message) : Exception(message)
{
    public int Code { get; } = code;
}

internal sealed record SearchResultItem(float Score, string SourcePath, string Title, int ChunkIndex, string Text);
internal sealed record ChunkItem(int ChunkIndex, string Text, string Title, string SourcePath);
internal sealed record SourceItem(string SourcePath, string Title, int ChunkCount);
internal sealed record HealthItem(string Status, bool QdrantCollectionExists, ulong IndexedPoints, bool EmbeddingsOk, int EmbeddingVectorSize, string? EmbeddingsError);
