import "dotenv/config";
import OpenAI from "openai";

//const openai = new OpenAI();

const openai = new OpenAI({
  apiKey: process.env.GEMINI_API_KEY,
  baseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
});


// ==========================================
// 1. PURE RAG: Embed & Cosine Similarity
// ==========================================
interface VectorRecord {
  text: string;
  embedding: number[];
}

function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

async function createVectorStore(chunks: string[]): Promise<VectorRecord[]> {
  const res = await openai.embeddings.create({
    model: "gemini-embedding-001",
    input: chunks,
  });

  return chunks.map((text, idx) => ({
    text,
    embedding: res.data[idx].embedding,
  }));
}

async function searchVectorStore(
  store: VectorRecord[],
  query: string,
  topK = 2
): Promise<string[]> {
  const queryRes = await openai.embeddings.create({
    model: "gemini-embedding-001",
    input: query,
  });
  const queryVec = queryRes.data[0].embedding;

  return store
    .map((item) => ({
      text: item.text,
      score: cosineSimilarity(queryVec, item.embedding),
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, topK)
    .map((item) => item.text);
}

// ==========================================
// 2. TOOL SCHEMA (What the LLM sees)
// ==========================================
const tools: OpenAI.Chat.Completions.ChatCompletionTool[] = [
  {
    type: "function",
    function: {
      name: "search_engineering_docs",
      description:
        "Search internal engineering rules for Node.js, deployments, and databases.",
      parameters: {
        type: "object",
        properties: {
          query: {
            type: "string",
            description: "The search query to look up in the docs",
          },
        },
        required: ["query"],
      },
    },
  },
];

// ==========================================
// 3. THE AGENTIC LOOP (Plain while-loop)
// ==========================================
async function runAgent(userQuestion: string, vectorStore: VectorRecord[]) {
  console.log(`\n--- User: "${userQuestion}" ---`);

  // Conversation state is just an array of messages
  const messages: OpenAI.Chat.Completions.ChatCompletionMessageParam[] = [
    {
      role: "system",
      content:
        "You are a helpful engineering assistant. Use the search_engineering_docs tool whenever you need company rules. Otherwise answer directly.",
    },
    { role: "user", content: userQuestion },
  ];

  console.log(" messages++++++++", messages);

  // Loop up to 5 turns (prevents infinite loops)
  for (let step = 1; step <= 5; step++) {
    const response = await openai.chat.completions.create({
      model: "gemini-3.5-flash-lite",
      messages,
      tools,
      temperature: 0,
    });
    
      console.log(" response+++++", response);

    const assistantMessage = response.choices[0].message;
    messages.push(assistantMessage); // Save assistant turn to history

    // Case A: The LLM did NOT request any tools -> We are done!
    if (!assistantMessage.tool_calls || assistantMessage.tool_calls.length === 0) {
      console.log(`Final Answer (Step ${step}): ${assistantMessage.content}`);
      return;
    }

    // Case B: The LLM decided to call our RAG tool
    for (const toolCall of assistantMessage.tool_calls) {
      if (toolCall.function.name === "search_engineering_docs") {
        const args = JSON.parse(toolCall.function.arguments);
        console.log(`[Step ${step}] Agent called RAG tool with query: "${args.query}"`);

        // Run vector search
        const retrievedChunks = await searchVectorStore(vectorStore, args.query, 2);
        const toolResult = retrievedChunks.join("\n---\n");

        // Append the retrieved chunks back into messages as role: "tool"
        messages.push({
          role: "tool",
          tool_call_id: toolCall.id,
          content: toolResult,
        });
      }
    }
    // Loop repeats so the LLM can read the tool result and answer
  }
}

// ==========================================
// 4. RUN IT
// ==========================================
async function main() {
  const knowledgeBase = [
    "Node.js Services: Must drain active HTTP connections for 15 seconds on SIGTERM before exiting.",
    "Database Policy: Any PostgreSQL query taking longer than 500ms must be analyzed with EXPLAIN.",
    "Deployment Schedule: Production deployments are frozen every Friday after 2:00 PM.",
  ];

  console.log("Indexing documents...");
  const vectorStore = await createVectorStore(knowledgeBase);

  // Test 1: Triggers the RAG tool
  await runAgent("When are production deployments frozen?", vectorStore);

  // Test 2: Skips RAG completely (agent decides it doesn't need the tool)
  await runAgent("What is the HTTP status code for Not Found?", vectorStore);
}

main();
