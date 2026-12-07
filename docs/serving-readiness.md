# Serving readiness and immutable model serving

The container runs as UID 10001 and expects a readable trusted artifact set
mounted at `/app/models` (or the configured model directory). Configure
the serving API key and restrict network access before exposing the API.
Artifacts are loaded once per process; mount the complete set before startup
and restart after atomically replacing it. Never mount untrusted serialized
artifacts. The provided profile is CPU-only; use a compatible artifact and
validated CPU timing.

- Use `GET /livez` for process liveness and `GET /readyz` for routing.
  The probe exposes no model details. It returns 503 when the artifact set
  cannot load; prediction dependencies also return 503 in that state.
- The container's health check and Compose dashboard dependency use readiness.
  A process can be live while still unsafe to route traffic to. Investigate
  startup logs for artifact errors before restarting.
- Serving-time model writes are disabled by default and explicitly disabled
  in Compose. Drift can still be observed; evaluate candidate updates
  offline, validate, version and replace the model set as a unit.
- Production acceptance still requires a real container build, trusted
  representative validation data, passing latency/workload limits, protected
  networking, and a rollback exercise. Do not route production traffic based
  on synthetic probe checks alone.
