# System Architecture

The following diagram illustrates the complete end-to-end architecture of the DocPacket Intelligence pipeline, including both the "Inference Mode" (processing new PDFs) and the "Benchmark Mode" (evaluating against pre-built indexes).

```mermaid
graph TD
    %% --------------------------------------------------------
    %% STAGE 1: BOUNDARY DETECTION
    %% --------------------------------------------------------
    subgraph Stage 1: Document Intelligence
        A[Input Packet OCR Pages] --> B(Extract Consecutive Page Pairs)
        B --> C{XLM-R Classifier}
        C -- Prediction = 1 --> D[New Document Boundary]
        C -- Prediction = 0 --> E[Continuation]
    end

    %% --------------------------------------------------------
    %% STAGE 2: STRUCTURING
    %% --------------------------------------------------------
    subgraph Stage 2: Document Structuring
        D & E --> F[Group Pages into Documents]
        F --> G[Extract Structural Elements\nHeadings, Paragraphs, Lists]
        G --> H[Generate Overlapping Chunks\nMax 1800 chars / 150 overlap]
        H --> I[(JSON/JSONL Document Store)]
    end

    %% --------------------------------------------------------
    %% STAGE 3: RETRIEVAL
    %% --------------------------------------------------------
    subgraph Stage 3: Evidence Retrieval
      
        %% Indexing Phase
        I -->|Benchmark Mode| J1[(Prebuilt HF Indexes)]
        I -->|Inference Mode| J2[(On-the-fly Indexing)]
      
        J1 & J2 -.-> K1[BM25 Index]
        J1 & J2 -.-> K2[FAISS Dense Index\nmultilingual-e5-small]

        %% Query Phase
        Q[User Query] --> L1(BM25 Search)
        Q --> L2(Dense Embedding Search)
      
        K1 --> L1
        K2 --> L2
      
        L1 & L2 --> M(Reciprocal Rank Fusion - RRF)
      
      
        M --> N[Final Top-K Evidence Results]
    end
  
    %% Assets
    subgraph Assets
        HF1((Hugging Face Hub\nBoundary Model)) -.-> C
        HF2((Hugging Face Hub\nRetrieval Indexes)) -.-> J1
    end

    classDef stage fill:#f9f9f9,stroke:#333,stroke-width:2px;
    class Stage1,Stage2,Stage3 stage;
```
