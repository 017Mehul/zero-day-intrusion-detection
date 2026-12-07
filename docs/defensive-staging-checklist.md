# Defensive detector staging gates

Start in shadow mode with no network enforcement. The benchmark results do not establish detection performance on another network.

1. Set `SA_ZD_NIDS_REQUIRE_API_KEY=1` and provision `SA_ZD_NIDS_API_KEY` from the deployment secret store. Use a randomly generated ASCII key; never put it into Git or logs. In Compose both API and dashboard receive the key, but only the API needs the required-key flag. Without a key, required mode refuses startup; with it, unauthenticated API requests return 401. The loopback-only local demo remains optional-auth by default. Use a private network, external TLS and distributed rate limiting for staging.
2. Keep serving-time adaptation off. Mount only artifacts built in your controlled pipeline. Record the preprocessor, classifier, autoencoder and schema versions alongside the container image digest.
3. Use approved, sanitized labeled flow aggregates. Validate feature names, units, extraction windows, split chronology, class support and feature missingness. Measure benign alerts per thousand flows and per hour, precision/recall, ingestion lag and prediction p95. Do not transfer or store raw capture by default.
4. Agree on acceptable analyst alert workload and latency before reviewing shadow results. Keep a previous approved artifact set and rehearse restoring it. Sign off with the target network's data owner before considering real alert delivery.

No live network, raw traffic or model artifact has been validated by this checklist alone.
