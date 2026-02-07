const express = require('express');
const { BedrockRuntimeClient, InvokeModelCommand } = require('@aws-sdk/client-bedrock-runtime');

// Load environment variables
const PORT = process.env.PORT || 8090;
const REGION = process.env.AWS_REGION || 'us-east-1';
const MODEL_ID = process.env.MODEL_ID || 'amazon.titan-embed-text-v2:0';
const MAX_RETRIES = parseInt(process.env.MAX_RETRIES || '3', 10);
const MAX_CONCURRENT = parseInt(process.env.MAX_CONCURRENT || '5', 10);
const RETRY_DELAYS = [1000, 2000, 4000];

const app = express();
app.use(express.json());

// Initialize Bedrock client
const bedrockClient = new BedrockRuntimeClient({ region: REGION });

// Concurrency control
let activeRequests = 0;
const requestQueue = [];

// Utility functions
const sleep = (ms) => new Promise(resolve => setTimeout(resolve, ms));

// Validate AWS setup on startup
async function validateAWS() {
  console.log('\n🔍 Checking AWS configuration...\n');
  
  try {
    // Test Bedrock access with minimal request
    const testPayload = {
      inputText: 'test',
      dimensions: 1024,
      normalize: true
    };

    const command = new InvokeModelCommand({
      modelId: MODEL_ID,
      contentType: 'application/json',
      accept: 'application/json',
      body: JSON.stringify(testPayload)
    });

    await bedrockClient.send(command);
    
    console.log('  ✓ AWS credentials valid');
    console.log('  ✓ Bedrock access confirmed');
    console.log(`  ✓ Model ${MODEL_ID} available\n`);
    return true;
    
  } catch (err) {
    console.error('  ✗ AWS Setup Error\n');
    
    if (err.name === 'CredentialsProviderError' || err.message.includes('Could not load credentials')) {
      console.error('  No AWS credentials found.\n');
      console.error('  Setup options:');
      console.error('    1. Run: aws configure');
      console.error('    2. Set environment variables:');
      console.error('       export AWS_ACCESS_KEY_ID=your_key');
      console.error('       export AWS_SECRET_ACCESS_KEY=your_secret');
      console.error('    3. Use IAM role (automatic on EC2/Lambda)\n');
      
    } else if (err.name === 'AccessDeniedException' || err.message.includes('AccessDenied')) {
      console.error('  Bedrock access denied.\n');
      console.error('  Your IAM user/role needs this policy:');
      console.error('  {');
      console.error('    "Effect": "Allow",');
      console.error('    "Action": "bedrock:InvokeModel",');
      console.error(`    "Resource": "arn:aws:bedrock:${REGION}::foundation-model/${MODEL_ID}"`);
      console.error('  }\n');
      
    } else if (err.name === 'ResourceNotFoundException') {
      console.error(`  Model not found: ${MODEL_ID}\n`);
      console.error('  Check that:');
      console.error(`    1. Model is available in region ${REGION}`);
      console.error('    2. Model ID is correct');
      console.error('    3. You have model access enabled in Bedrock console\n');
      
    } else if (err.message.includes('getaddrinfo') || err.message.includes('ENOTFOUND')) {
      console.error('  Network error - cannot reach AWS.\n');
      console.error('  Check your internet connection.\n');
      
    } else {
      console.error(`  ${err.name}: ${err.message}\n`);
    }
    
    return false;
  }
}

// Call Bedrock with retry logic
async function callBedrockWithRetry(text, attempt = 0) {
  try {
    const payload = {
      inputText: text,
      dimensions: 1024,
      normalize: true
    };

    const command = new InvokeModelCommand({
      modelId: MODEL_ID,
      contentType: 'application/json',
      accept: 'application/json',
      body: JSON.stringify(payload)
    });

    const response = await bedrockClient.send(command);
    const responseBody = JSON.parse(new TextDecoder().decode(response.body));
    
    return responseBody.embedding;
  } catch (error) {
    if (attempt < MAX_RETRIES - 1) {
      console.log(`  Retry ${attempt + 1}/${MAX_RETRIES}: ${error.message}`);
      await sleep(RETRY_DELAYS[attempt]);
      return callBedrockWithRetry(text, attempt + 1);
    }
    throw error;
  }
}

// Concurrency-controlled embedding function
async function getEmbedding(text) {
  if (activeRequests >= MAX_CONCURRENT) {
    await new Promise(resolve => requestQueue.push(resolve));
  }

  activeRequests++;
  try {
    return await callBedrockWithRetry(text);
  } finally {
    activeRequests--;
    if (requestQueue.length > 0) {
      const next = requestQueue.shift();
      next();
    }
  }
}

// Health check endpoint
app.get('/health', (req, res) => {
  res.json({
    status: 'ok',
    service: 'bedrock-embed-proxy',
    model: MODEL_ID,
    region: REGION,
    activeRequests,
    queuedRequests: requestQueue.length
  });
});

// OpenAI-compatible embeddings endpoint
app.post('/v1/embeddings', async (req, res) => {
  const startTime = Date.now();
  
  try {
    const { input, model } = req.body;

    if (!input) {
      return res.status(400).json({
        error: {
          message: 'Missing required parameter: input',
          type: 'invalid_request_error'
        }
      });
    }

    const inputs = Array.isArray(input) ? input : [input];
    
    const embeddings = await Promise.all(
      inputs.map(async (text, index) => {
        const embedding = await getEmbedding(text);
        return {
          object: 'embedding',
          embedding,
          index
        };
      })
    );

    const response = {
      object: 'list',
      data: embeddings,
      model: model || MODEL_ID,
      usage: {
        prompt_tokens: inputs.reduce((sum, text) => sum + text.split(/\s+/).length, 0),
        total_tokens: inputs.reduce((sum, text) => sum + text.split(/\s+/).length, 0)
      }
    };

    const duration = Date.now() - startTime;
    console.log(`Embeddings: ${embeddings.length} items in ${duration}ms`);
    
    res.json(response);
  } catch (error) {
    console.error('Error:', error.message);
    res.status(500).json({
      error: {
        message: error.message,
        type: 'server_error'
      }
    });
  }
});

// Start server
async function start() {
  const valid = await validateAWS();
  
  if (!valid) {
    console.error('Fix AWS configuration and try again.\n');
    process.exit(1);
  }

  app.listen(PORT, () => {
    console.log('─'.repeat(50));
    console.log(`🚀 Bedrock Embed Proxy running on port ${PORT}`);
    console.log('─'.repeat(50));
    console.log(`   Model:       ${MODEL_ID}`);
    console.log(`   Region:      ${REGION}`);
    console.log(`   Concurrency: ${MAX_CONCURRENT}`);
    console.log(`   Retries:     ${MAX_RETRIES}`);
    console.log('─'.repeat(50));
    console.log(`   POST http://localhost:${PORT}/v1/embeddings`);
    console.log(`   GET  http://localhost:${PORT}/health`);
    console.log('─'.repeat(50) + '\n');
  });
}

start();

// Graceful shutdown
process.on('SIGTERM', () => {
  console.log('\nShutting down...');
  process.exit(0);
});

process.on('SIGINT', () => {
  console.log('\nShutting down...');
  process.exit(0);
});
