# Architecture

```mermaid
flowchart TD
    C[case.json<br/>invoice_id] --> P[pipeline.run_case<br/>opens trace]
    P --> OV[[get_invoice_overview tool]]
    OV --> O{{Orchestrator agent<br/>ORCHESTRATOR_MODEL}}
    O -->|model plan| G[Plan guard<br/>adds required / removes impossible<br/>specialists, logs corrections]
    G --> VR{{Vendor Risk agent}}
    VR -->|DUPLICATE or VENDOR_BLOCKED| STOP[stop early:<br/>line checks skipped]
    VR -->|otherwise| PAR
    subgraph PAR[in parallel, per plan]
      RC{{Receipt agent}}
      PR{{Pricing agent}}
      TX{{Tax agent}}
    end
    subgraph VAL[Validator, per specialist]
      V1[Pydantic schema] --> V2[grounding: cited IDs seen in own tool results]
      V2 --> V3[cross-check vs rules.py engine]
      V3 -->|disagree, max 2| RETRY[retry agent with feedback]
      V3 -->|still wrong / model down| OVR[engine finding<br/>flagged validator_override]
    end
    VR -.-> VAL
    PAR -.-> VAL
    STOP --> D
    VAL --> D[decision.py<br/>AP-POL 7.1 priority, 7 table, 8 approvals,<br/>citations]
    D --> S[result schema check]
    S -->|hold| L{{Vendor Letter agent<br/>template fallback}}
    S --> A{needs_human and<br/>not --auto-approve?}
    L --> A
    A -->|yes| PAUSE[out/runs/run_id.json<br/>approve / reject / change<br/>CLI or approval screen]
    A -->|no| W[writers.py]
    PAUSE -->|approve or change| W
    PAUSE -->|reject| NONE[nothing written]
    W --> ERP[(mock_system/erp_payment_status.jsonl)]
    W --> OUT[(mock_system/outbox/invoice_id.md)]
    P -.every model call, tool call, plan, validation, write.-> T[(out/traces/trace_id.jsonl)]
```

## Agents and tools

| Agent | Model | Tools (read-only) | Can return |
|---|---|---|---|
| Orchestrator | `ORCHESTRATOR_MODEL` | `get_invoice_overview` | plan: specialists to run, skipped + why |
| Vendor Risk | `SPECIALIST_MODEL` | `get_vendor`, `find_possible_duplicates`, `check_bank_change` | DUPLICATE, VENDOR_BLOCKED, BANK_CHANGE_RISK |
| Receipt | `SPECIALIST_MODEL` | `get_purchase_order`, `get_grn_for_po`, `compare_quantities` | UNKNOWN_PO, MISSING_GRN, QTY_SHORT |
| Pricing | `SPECIALIST_MODEL` | `get_po_lines`, `compare_price`, and only when documents exist: `list_vendor_agreements`, `read_agreement`, `read_vendor_email` | PRICE_VARIANCE |
| Tax | `SPECIALIST_MODEL` | `get_item_gst_rates`, `check_gst_total` | GST_MISMATCH |
| Vendor Letter | `LETTER_MODEL` | none (gets exact line figures) | hold email; template if it misses a line |

The tools do every comparison with exact `Decimal` arithmetic. Models decide which tools to call,
which documents count (for example, whether an agreement is signed and applies) and how to explain the
result. They never do arithmetic.

## Where determinism sits

`rules.py` is a complete policy engine built from the same tools. It plays three roles:
1. **Cross-check** for every specialist finding (the validator).
2. **Fallback** when a model is unavailable or still wrong after 2 retries (`validator_override`).
3. **Rules-only mode** (`USE_LLM=false`): it runs the whole pipeline with no model calls, which is useful offline and in CI.
