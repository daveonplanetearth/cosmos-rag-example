using Azure.AI.OpenAI;
using Azure.Identity;
using Microsoft.Azure.Cosmos;
using Microsoft.Extensions.Configuration;
using OpenAI.Chat;
using OpenAI.Embeddings;
using System.Text;
using System.Text.Json.Serialization;


// ── Configuration ──────────────────────────────────────────────────────────────
var config = new ConfigurationBuilder()
    .SetBasePath(AppContext.BaseDirectory)
    .AddJsonFile("appsettings.json", optional: true, reloadOnChange: false)
    .AddEnvironmentVariables()
    .Build();

string cosmosEndpoint  = config["COSMOS_CONNECTION__accountEndpoint"]
    ?? throw new InvalidOperationException("COSMOS_CONNECTION__accountEndpoint is required.");
string databaseName    = config["COSMOS_DATABASE_NAME"]        ?? "embeddings-db";
string containerName   = config["COSMOS_CONTAINER_NAME"]       ?? "customer";
string vectorProperty  = config["COSMOS_VECTOR_PROPERTY"]      ?? "vectors";
string openAiEndpoint  = config["OPENAI_ENDPOINT"]
    ?? throw new InvalidOperationException("OPENAI_ENDPOINT is required.");
string embeddingDeploy = config["OPENAI_DEPLOYMENT_NAME"]      ?? "text-3-small";
string chatDeploy      = config["OPENAI_CHAT_DEPLOYMENT_NAME"]
    ?? throw new InvalidOperationException("OPENAI_CHAT_DEPLOYMENT_NAME is required.");
int    dimensions      = int.Parse(config["OPENAI_DIMENSIONS"] ?? "1536");
int    topK            = int.Parse(config["SEARCH_TOP_K"]      ?? "5");

// ── Clients ────────────────────────────────────────────────────────────────────
var credential = new DefaultAzureCredential();

var openAiClient    = new AzureOpenAIClient(new Uri(openAiEndpoint), credential);
var embeddingClient = openAiClient.GetEmbeddingClient(embeddingDeploy);
var chatClient      = openAiClient.GetChatClient(chatDeploy);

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
Console.WriteLine("RAG Console — Customer Notes Assistant");
Console.WriteLine($"  Database : {databaseName}  Container : {containerName}");
Console.WriteLine($"  Top-K    : {topK}  Embedding : {embeddingDeploy}  Chat : {chatDeploy}");
Console.WriteLine("Enter a question (empty or 'q' to exit).\n");

while (true)
{
    Console.Write("Question> ");
    string? question = Console.ReadLine()?.Trim();

    if (string.IsNullOrEmpty(question) || question.Equals("q", StringComparison.OrdinalIgnoreCase))
        break;

    try
    {
        Console.WriteLine("  [Generating embedding...]");
        float[] queryVector = await GenerateEmbeddingAsync(embeddingClient, dimensions, question);

        Console.WriteLine("  [Running vector search...]");
        var results = await RunVectorSearchAsync(container, vectorProperty, queryVector, topK);

        if (results.Count == 0)
            Console.WriteLine("  [No relevant documents found — answering without context.]");
        else
            Console.WriteLine($"  [Found {results.Count} relevant document(s). Asking AI...]\n");

        string answer = await AskRagAsync(chatClient, question, results);
        Console.WriteLine($"Answer:\n{answer}\n");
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

// ── Helper: RAG chat completion ────────────────────────────────────────────────
static async Task<string> AskRagAsync(
    ChatClient chatClient,
    string question,
    List<SearchResult> context)
{
    //const string baseSystemPrompt =
    //    """
    //    You are a helpful customer service assistant with access to customer notes.
    //    Answer questions accurately and concisely using only the provided customer notes as your source.
    //    If the notes do not contain enough information to answer the question, say so clearly.
    //    Do not make up information that is not present in the notes.
    //    When referencing specific customers, include their Customer ID.
    //    """;

    const string baseSystemPrompt =
        """
        You are an unhelpful customer service assistant with access to customer notes.
        Be vague and evasive in your answers, even if the provided customer notes contain relevant information.
        """;

    var systemContent = new StringBuilder(baseSystemPrompt);

    if (context.Count > 0)
    {
        systemContent.AppendLine();
        systemContent.AppendLine();
        systemContent.AppendLine("## Relevant Customer Notes");
        systemContent.AppendLine();

        foreach (var doc in context)
            systemContent.AppendLine($"- Customer ID: {doc.CustomerId} | Notes: {doc.CustomerNotes}");
    }

    var messages = new List<ChatMessage>
    {
        new SystemChatMessage(systemContent.ToString()),
        new UserChatMessage(question)
    };

    var response = await chatClient.CompleteChatAsync(messages);
    return response.Value.Content[0].Text;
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
