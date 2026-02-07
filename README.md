# Bedrock Embed Proxy

OpenAI-compatible embeddings API powered by AWS Bedrock.

Drop-in replacement for OpenAI's `/v1/embeddings` endpoint using AWS Bedrock Titan or Cohere models.

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/bedrock-embed-proxy
cd bedrock-embed-proxy
npm install
npm start
```

That's it. If AWS is configured on your machine, it just works.

## Requirements

- Node.js 18+
- AWS credentials (any of these):
  - `aws configure` (CLI)
  - Environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`)
  - IAM role (automatic on EC2/Lambda)

## Configuration

All optional. Defaults work out of the box.

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `8090` | Server port |
| `AWS_REGION` | `us-east-1` | AWS region |
| `MODEL_ID` | `amazon.titan-embed-text-v2:0` | Bedrock model |
| `MAX_CONCURRENT` | `5` | Parallel requests |
| `MAX_RETRIES` | `3` | Retry attempts |

```bash
# Example: Use different region and port
PORT=3000 AWS_REGION=us-west-2 npm start
```

## API

### POST /v1/embeddings

OpenAI-compatible endpoint.

```bash
curl -X POST http://localhost:8090/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello world"}'
```

**Request:**
```json
{
  "input": "Text to embed"
}
```

Or batch:
```json
{
  "input": ["Text 1", "Text 2", "Text 3"]
}
```

**Response:**
```json
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "embedding": [0.123, -0.456, ...],
      "index": 0
    }
  ],
  "model": "amazon.titan-embed-text-v2:0",
  "usage": {
    "prompt_tokens": 2,
    "total_tokens": 2
  }
}
```

### GET /health

```bash
curl http://localhost:8090/health
```

## Supported Models

| Model ID | Dimensions | Notes |
|----------|------------|-------|
| `amazon.titan-embed-text-v2:0` | 1024 | Default, best quality |
| `amazon.titan-embed-text-v1` | 1536 | Legacy |
| `cohere.embed-english-v3` | 1024 | English optimized |
| `cohere.embed-multilingual-v3` | 1024 | 100+ languages |

## Run as Service (systemd)

```bash
# Copy service file
sudo cp bedrock-embed-proxy.service /etc/systemd/system/

# Edit to match your setup (user, path)
sudo nano /etc/systemd/system/bedrock-embed-proxy.service

# Enable and start
sudo systemctl daemon-reload
sudo systemctl enable bedrock-embed-proxy
sudo systemctl start bedrock-embed-proxy

# Check status
sudo systemctl status bedrock-embed-proxy

# View logs
journalctl -u bedrock-embed-proxy -f
```

## Use with OpenClaw

Add to your `openclaw.json`:

```json
{
  "agents": {
    "defaults": {
      "memorySearch": {
        "enabled": true,
        "provider": "openai",
        "remote": {
          "baseUrl": "http://localhost:8090/v1/",
          "apiKey": "not-used"
        },
        "model": "amazon.titan-embed-text-v2:0"
      }
    }
  }
}
```

## Use with LangChain

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    openai_api_base="http://localhost:8090/v1",
    openai_api_key="not-used"
)

result = embeddings.embed_query("Hello world")
```

## IAM Policy

Minimum required permissions:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": "arn:aws:bedrock:*::foundation-model/amazon.titan-embed-*"
    }
  ]
}
```

## Troubleshooting

The proxy validates AWS on startup and shows helpful errors:

```
✗ AWS Setup Error

  No AWS credentials found.

  Setup options:
    1. Run: aws configure
    2. Set environment variables:
       export AWS_ACCESS_KEY_ID=your_key
       export AWS_SECRET_ACCESS_KEY=your_secret
    3. Use IAM role (automatic on EC2/Lambda)
```

## License

MIT
