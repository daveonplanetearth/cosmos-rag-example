using Azure.Identity;
using Microsoft.Azure.Cosmos;
using Microsoft.Extensions.Configuration;
using System.Text.Json;
using System.Text.Json.Serialization;

// ── Configuration ──────────────────────────────────────────────────────────────
var config = new ConfigurationBuilder()
    .SetBasePath(AppContext.BaseDirectory)
    .AddJsonFile("appsettings.json", optional: true, reloadOnChange: false)
    .AddEnvironmentVariables()
    .Build();

string cosmosEndpoint = config["COSMOS_CONNECTION__accountEndpoint"]
    ?? throw new InvalidOperationException("COSMOS_CONNECTION__accountEndpoint is required.");
string databaseName  = config["COSMOS_DATABASE_NAME"]  ?? "embeddings-db";
string containerName = config["COSMOS_CONTAINER_NAME"] ?? "customer";
string dataFile      = config["IMPORT_DATA_FILE"]      ?? "sample-customer-data.json";

// ── Cosmos client ──────────────────────────────────────────────────────────────
var credential = new DefaultAzureCredential();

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

// ── Load data file ─────────────────────────────────────────────────────────────
Console.WriteLine("Import Console — Customer Data Loader");
Console.WriteLine($"  Database  : {databaseName}");
Console.WriteLine($"  Container : {containerName}");
Console.WriteLine($"  Data file : {dataFile}");
Console.WriteLine();

if (!File.Exists(dataFile))
    throw new FileNotFoundException($"Data file not found: {dataFile}");

string json = await File.ReadAllTextAsync(dataFile);
var documents = JsonSerializer.Deserialize<List<CustomerDocument>>(json)
    ?? throw new InvalidOperationException("Failed to deserialize data file.");

Console.WriteLine($"  Loaded {documents.Count} document(s). Starting import...\n");

// ── Import ─────────────────────────────────────────────────────────────────────
int inserted = 0;
int failed   = 0;

foreach (var doc in documents)
{
    try
    {
        await container.UpsertItemAsync(doc, new PartitionKey(doc.CustomerId));
        Console.WriteLine($"  [OK]      id={doc.Id}  customerId={doc.CustomerId}");
        inserted++;
    }
    catch (CosmosException ex)
    {
        Console.Error.WriteLine($"  [FAILED]  id={doc.Id}  status={ex.StatusCode}  {ex.Message}");
        failed++;
    }
}

Console.WriteLine();
Console.WriteLine($"Import complete — inserted/updated: {inserted}  failed: {failed}");
cosmosClient.Dispose();

// ── Document model ─────────────────────────────────────────────────────────────
internal sealed class CustomerDocument
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = "";

    [JsonPropertyName("customerId")]
    public int CustomerId { get; set; }

    [JsonPropertyName("customerNotes")]
    public string? CustomerNotes { get; set; }
}
