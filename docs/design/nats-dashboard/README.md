# Nats dashboard design checkpoint

Open [preview.html](preview.html) in a browser. This is the original standalone, read-only mockup with archived Aleph, GoblinMage and Inky values. It does not call the trainer, write state, or change the existing app.

## Next pass

- Keep the checkpoint comparison, but replace the card-heavy overview with a blue-toned library browser. Make the shard the main object: browse runs and their ordered shards, then open a shard record to inspect its packing.
- Show what went into that shard: source mix, packed positions, loss-bearing labels, packing efficiency and dropped/filtered counts when available. Use aligned histograms for pack fill or document lengths, and for per-root loss/deltas when the receipts actually contain those observations. Never fabricate histogram bins from checkpoint averages.
- Keep loss lanes separate from behavioral evidence; use links and compact rows rather than another wall of cards. Treat missing data as missing.
- Keep the inspector read-only. Run control and approval stay in the deterministic runner.

The comparison controls were checked with a mocked DOM. A live browser render was not verified in this pass.
