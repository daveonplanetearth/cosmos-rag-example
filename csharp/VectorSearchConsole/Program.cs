using Azure.AI.OpenAI;
using Azure.Identity;
using Microsoft.Azure.Cosmos;
using Microsoft.Extensions.Configuration;
using OpenAI.Embeddings;
using System.Text.Json.Serialization;

// ── Configuration ──────────────────────────────────────────────────────────────
var config = new ConfigurationBuilder()
    .SetBasePath(AppContext.BaseDirectory)
    .AddJsonFile("appsettings.json", optional: true, reloadOnChange: false)
    .AddEnvironmentVariables()
    .Build();

string cosmosEndpoint = config["COSMOS_CONNECTION__accountEndpoint"]
    ?? throw new InvalidOperationException("COSMOS_CONNECTION__accountEndpoint is required.");
string databaseName   = config["COSMOS_DATABASE_NAME"]   ?? "embeddings-db";
string containerName  = config["COSMOS_CONTAINER_NAME"]  ?? "customer";
string vectorProperty = config["COSMOS_VECTOR_PROPERTY"] ?? "vectors";
string openAiEndpoint = config["OPENAI_ENDPOINT"]
    ?? throw new InvalidOperationException("OPENAI_ENDPOINT is required.");
string deploymentName = config["OPENAI_DEPLOYMENT_NAME"] ?? "text-3-small";
int    dimensions     = int.Parse(config["OPENAI_DIMENSIONS"] ?? "1536");
int    topK           = int.Parse(config["SEARCH_TOP_K"]      ?? "5");

// ── Clients ────────────────────────────────────────────────────────────────────
var credential = new DefaultAzureCredential();

var embeddingClient = new AzureOpenAIClient(new Uri(openAiEndpoint), credential)
    .GetEmbeddingClient(deploymentName);

var cosmosClient = new CosmosClient(
    cosmosEndpoint,
    credential,
    new CosmosClientOptions
    {
        SerializerOptions = new CosmosSerializationOptions
        {
            PropertyNamingPolicy = CosmosPropertyNamingPolicy.CamelCase
        }
    });

var container = cosmosClient.GetContainer(databaseName, containerName);

// ── Main loop ──────────────────────────────────────────────────────────────────
Console.WriteLine("Vector Search Console");
Console.WriteLine($"  Database : {databaseName}  Container : {containerName}");
Console.WriteLine($"  Top-K    : {topK}  Dimensions: {dimensions}");
Console.WriteLine("Enter a search query (empty or 'q' to exit).\n");

while (true)
{
    Console.Write("Query> ");
    string? query = Console.ReadLine()?.Trim();

    if (string.IsNullOrEmpty(query) || query.Equals("q", StringComparison.OrdinalIgnoreCase))
        break;

    try
    {
        float[] queryVector = await GenerateEmbeddingAsync(embeddingClient, dimensions, query);
        var results = await RunVectorSearchAsync(container, vectorProperty, queryVector, topK);

        if (results.Count == 0)
        {
            Console.WriteLine("  (no results)\n");
            continue;
        }

        Console.WriteLine($"\n  {"Score",-12} {"Id",-10} {"CustomerId",-14} Notes");
        Console.WriteLine($"  {new string('-', 72)}");
        foreach (var r in results)
        {
            string notes = r.CustomerNotes?.Length > 60
                ? r.CustomerNotes[..57] + "..."
                : r.CustomerNotes ?? "";
            Console.WriteLine($"  {r.Score,-12:F6} {r.Id,-10} {r.CustomerId,-14} {notes}");
        }
        Console.WriteLine();
    }
    catch (Exception ex)
    {
        Console.Error.WriteLine($"  Error: {ex.Message}\n");
    }
}

Console.WriteLine("Goodbye.");
cosmosClient.Dispose();

// ── Helper: generate embedding ─────────────────────────────────────────────────
static async Task<float[]> GenerateEmbeddingAsync(
    EmbeddingClient client, int dimensions, string text)
{
    var options = new EmbeddingGenerationOptions { Dimensions = dimensions };
    var response = await client.GenerateEmbeddingAsync(text, options);
    return response.Value.ToFloats().ToArray();
}

// ── Helper: VectorDistance query ───────────────────────────────────────────────
static async Task<List<SearchResult>> RunVectorSearchAsync(
    Container container,
    string vectorProperty,
    float[] queryVector,
    int topK)
{
    // TOP + identical VectorDistance expressions in SELECT and ORDER BY are
    // required to engage the quantizedFlat index and avoid a full scan.
    string sql = $"""
        SELECT TOP @topK
            c.id,
            c.customerId,
            c.customerNotes,
            VectorDistance(c.{vectorProperty}, @queryVector) AS score
        FROM c
        ORDER BY VectorDistance(c.{vectorProperty}, @queryVector)
        """;

    var queryDef = new QueryDefinition(sql)
        .WithParameter("@topK",        topK)
        .WithParameter("@queryVector", queryVector);

    var results = new List<SearchResult>();
    using var feed = container.GetItemQueryIterator<SearchResult>(
        queryDef,
        requestOptions: new QueryRequestOptions { MaxItemCount = topK });

    while (feed.HasMoreResults)
    {
        var page = await feed.ReadNextAsync();
        results.AddRange(page);
    }

    return results;
}

// ── Result model ───────────────────────────────────────────────────────────────
internal sealed class SearchResult
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = "";

    [JsonPropertyName("customerId")]
    public string CustomerId { get; set; } = "";

    [JsonPropertyName("customerNotes")]
    public string? CustomerNotes { get; set; }

    [JsonPropertyName("score")]
    public double Score { get; set; }
}
