# Durable training journals and checkpoint mirrors

Use `FullConfig` and `run_full` for explicit fresh and resume calls. The journal
requires ordinary local POSIX storage with working file locks, directory fsync,
and atomic local rename. Use a VM-local directory for it, not Drive FUSE.
Existing `DriveCheckpointStore` behavior is unchanged.

- Supply a private, new local root for a fresh run and an exact identity mapping.
  Include immutable model, adapter, dataset and validation identifiers, tokenizer
  and masking settings, software and hardware topology, and scheduler configuration.
  Do not put raw examples, credentials, or account locations in identity metadata.
- Supply `initialize()`, `update(indices)`, `save(path)`, `load(path, step)`, and
  `finish(root, step)`. An update must represent one **completed optimizer
  step**. The serializer must include all state its training recipe depends on:
  adapter or trainable weights, optimizer tensors and ordered groups, scheduler
  and scaler if applicable, RNG streams, and any sampler/data cursor not already
  encoded by the step. Mirror files treat this as opaque bytes.
- The journal commits at step zero and at configured boundaries. Restart
  validates the newest local committed generation without silently falling back.
  Attempt/time limits are cooperative, not hard per-call timeouts.

## Optional mounted mirror

Create a **private, dedicated root for one run** on a confirmed mount, initialize
`DurableCheckpointMirror(mirror_root)`, and pass it to `run_full` along with
an `announce(ticket)` sink and, for reservation accounting across VM loss, an
`announce_attempt(record)` sink. Keep the latest verified ticket and highest
attempt reservation independently of the VM and mount. A ticket is serializable
with `ticket.as_dict()`. Keep one authorized writer; there is no distributed lock.

Each publication copies into a fresh generation, verifies mounted readback, and
writes `COMPLETE.json` last. It never renames, replaces, or automatically prunes
remote files. A mounted readback can come from a cache and is not proof of
service-side persistence. Size the mirror for multiple generations and do not
remove the last independently verified one.

On a replacement VM, configure the identical training identity and verify the
mount. Compute the expected identity via
`run_identity = full_stage_identity(config, identity_fields, mirrored=True)`,
not from the ticket. Pass the independently retained ticket to
`mirror.restore(ticket, new_local_root, expected_identity=run_identity, minimum_step=trusted_step_floor, minimum_attempt=trusted_attempt_floor)`.
The target must not exist. Restore verifies the whole generation and attempt ledger
before exposing the new local journal. It will not pick another generation on
failure. An intentional rollback requires selecting a known good older ticket
and an explicit step floor while preserving any later attempt reservations.
Then call `run_full(..., resume=True)`. A recovered training checkpoint does
not attest that final validation or delivery completed on the lost VM.

Hashes detect corruption relative to a trusted ticket; they do not authenticate
a party able to replace the ticket. Deserialize only checkpoints from your
trusted pipeline; constrained deserialization is not a sandbox. Keep outputs
private because weights and optimizer state may contain data-derived information.
Exact replay is tested with synthetic CPU state. It is not promised across
GPU types, software builds, nondeterministic kernels, or Drive client behavior.
