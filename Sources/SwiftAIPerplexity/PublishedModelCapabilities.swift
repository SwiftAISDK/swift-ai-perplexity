import SwiftAIProvider

/// Endpoint metadata from the published npm model catalog. No credentials are required.
public func perplexityModelCapabilities(_ modelID: String) -> AIModelCapabilityDescription? {
    publishedModelCatalog.description(for: modelID)
}

// Source: @ai-sdk/perplexity@5.0.55 published model capability lookup.
private let publishedModelCatalog = try! AIModelCapabilityCatalog(
    provider: "perplexity",
    groupsJSON: #"""
    [
      {
        "endpoints": {
          "agent": {
            "capabilities": {
              "inputs": {
                "audio": false,
                "image": true
              },
              "objectGeneration": true,
              "reasoning": {
                "support": {
                  "condition": "Availability and effort levels depend on the routed model."
                }
              },
              "sampling": {
                "frequencyPenalty": false,
                "logprobs": false,
                "presencePenalty": false,
                "seed": false,
                "stopSequences": false,
                "temperature": "unknown",
                "topK": false,
                "topP": "unknown"
              },
              "tools": {
                "streaming": true,
                "usage": true
              }
            },
            "operation": "language",
            "providerOptions": {
              "instructions": {
                "description": "Top-level Agent API instructions.",
                "support": true
              },
              "language_preference": {
                "description": "Preferred response language.",
                "support": true
              },
              "max_steps": {
                "description": "Maximum number of agentic steps.",
                "support": true
              },
              "max_tool_calls": {
                "description": "Maximum number of native tool calls.",
                "support": true
              },
              "models": {
                "description": "Fallback models for Agent API routing.",
                "support": true
              },
              "previous_response_id": {
                "description": "Continue an earlier Agent API response.",
                "support": true
              },
              "reasoning": {
                "description": "Agent API reasoning configuration.",
                "support": {
                  "condition": "Availability and effort levels depend on the routed model."
                }
              },
              "skills": {
                "description": "Agent API skill configuration.",
                "support": true
              },
              "store": {
                "description": "Allow later retrieval of the response.",
                "support": true
              },
              "tools": {
                "description": "Native Agent API tools.",
                "support": true
              }
            }
          }
        },
        "modelIDs": [
          "fast",
          "low",
          "medium",
          "high",
          "xhigh"
        ]
      },
      {
        "endpoints": {
          "embedding": {
            "capabilities": {
              "customDimensions": true,
              "defaultDimensions": 1024,
              "encodingFormats": [
                "base64_int8",
                "base64_binary"
              ],
              "maxEmbeddingsPerCall": 512,
              "minimumDimensions": 128,
              "supportsParallelCalls": true
            },
            "operation": "embedding",
            "providerOptions": {
              "dimensions": {
                "description": "Output dimensions through Matryoshka truncation.",
                "support": true
              },
              "encodingFormat": {
                "description": "Quantized embedding encoding format.",
                "support": true
              }
            }
          }
        },
        "modelIDs": [
          "pplx-embed-v1-0.6b"
        ]
      },
      {
        "endpoints": {
          "embedding": {
            "capabilities": {
              "customDimensions": true,
              "defaultDimensions": 2560,
              "encodingFormats": [
                "base64_int8",
                "base64_binary"
              ],
              "maxEmbeddingsPerCall": 512,
              "minimumDimensions": 128,
              "supportsParallelCalls": true
            },
            "operation": "embedding",
            "providerOptions": {
              "dimensions": {
                "description": "Output dimensions through Matryoshka truncation.",
                "support": true
              },
              "encodingFormat": {
                "description": "Quantized embedding encoding format.",
                "support": true
              }
            }
          }
        },
        "modelIDs": [
          "pplx-embed-v1-4b"
        ]
      },
      {
        "endpoints": {
          "decision": {
            "capabilities": {
              "inputs": {
                "image": true
              },
              "maxChoiceOptions": 255,
              "maxImages": 8,
              "maxOutputTokens": false,
              "maxQuestions": 128,
              "maxScoreLevels": 10,
              "questionTypes": {
                "boolean": true,
                "box": false,
                "choice": true,
                "score": true
              },
              "reasoning": false,
              "supportedMediaTypes": [
                "image/png",
                "image/jpeg",
                "image/webp"
              ],
              "supportedQuestionTypes": [
                "choice",
                "score",
                "boolean"
              ]
            },
            "operation": "decision",
            "providerOptions": {
              "maxStaleness": {
                "description": "Maximum fetched-page age in seconds.",
                "support": true
              },
              "mode": {
                "description": "Ground decisions in web search results.",
                "support": true
              }
            }
          }
        },
        "modelIDs": [
          "pplx-decider-v1.3",
          "pplx-decider-flash-v1.3",
          "pplx-decider-v1.2",
          "pplx-decider-flash-v1.2",
          "pplx-decider-latest",
          "pplx-decider-flash-latest",
          "perplexity/pplx-decider-latest",
          "perplexity/pplx-decider-flash-latest",
          "pplx-decider-v1.1-27b",
          "pplx-decider-v1-27b"
        ]
      }
    ]
    """#
)
