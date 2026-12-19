# Demo guide

## 1. Models

Place the checked model bundle under `artifacts/current/`:

```text
artifacts/current/
  SHA256SUMS
  manifest.json
  models/m1.onnx
  models/m2.onnx
  models/m3.gguf
```

The Compose llama.cpp service loads `models/m3.gguf`; the deployed pipeline also uses M1 and M2.
The model download location is pending confirmation from the team.

Source: [src/orgmemory/deploy/demo.md](../src/orgmemory/deploy/demo.md) and [Makefile](../Makefile).
To verify a bundle already present locally, run `make artifacts` (source: [Makefile](../Makefile)).
It checks files against `SHA256SUMS`. If that file is absent, the target creates a manifest from
the local files first; that records their hashes but does not confirm their provenance.

## 2. Start the services with Docker Compose

With the required models and data in place, start both services:

```bash
docker compose up -d
```

Source: [src/orgmemory/deploy/demo.md](../src/orgmemory/deploy/demo.md). The Compose file maps the
API to port 8000 and llama.cpp to port 8080; it mounts `artifacts/` and `data/` read-only
([docker-compose.yml](../docker-compose.yml)).

## 3. Open the browser UI

Open [http://localhost:8000/](http://localhost:8000/) on the demo computer. The UI currently
requires a username and password. The API authenticates the account and assigns its configured
persona; the `X-Persona` header is for development/tests (and the CPU benchmark), not the normal
Compose login flow.

Sources: [src/orgmemory/deploy/demo.md](../src/orgmemory/deploy/demo.md),
[src/orgmemory/app/api.py](../src/orgmemory/app/api.py),
[src/orgmemory/app/accounts.py](../src/orgmemory/app/accounts.py), and
[ui/src/components/LoginView.tsx](../ui/src/components/LoginView.tsx).

## 4. Open the UI on a phone over HTTPS

Use the laptop’s hotspot or another local network that lets the phone reach the laptop. Have
`mkcert` available, create a local CA, and install its `rootCA.pem` on the phone as a trusted
certificate. Generate a certificate for the laptop’s hotspot IP:

```bash
mkcert -install
mkcert -CAROOT
mkdir -p data/interim/certs
LAPTOP_IP=192.168.43.27   # replace with the laptop's hotspot IP
mkcert -cert-file data/interim/certs/laptop.pem \
  -key-file data/interim/certs/laptop-key.pem \
  localhost 127.0.0.1 "$LAPTOP_IP" orgmemory.local
```

Start llama.cpp and run the API with the local certificate:

```bash
docker compose up -d llm
```

The laptop needs the Python environment and dependencies described in [README.md](../README.md).
This command starts the API directly on the laptop:

```bash
ORGMEMORY_CONFIG=configs/ablation/row_10q_deployed.yaml \
ORGMEMORY_LLM_URL=http://127.0.0.1:8080 \
python -m uvicorn orgmemory.app.api:app --host 0.0.0.0 --port 8443 \
  --ssl-certfile data/interim/certs/laptop.pem \
  --ssl-keyfile data/interim/certs/laptop-key.pem
```

Open `https://<LAPTOP_IP>:8443/` on the phone and sign in with the team-provided demo account.
The local CA and HTTPS steps are from [src/orgmemory/deploy/demo.md](../src/orgmemory/deploy/demo.md);
the service command and ports are also configured in [docker-compose.yml](../docker-compose.yml).

## 5. Prepare to run without internet

Once the model bundle is present, prepare the Compose images while internet is available:

```bash
docker compose pull
docker compose build
```

Then disconnect from the internet, verify the local artifact bundle, and start the services:

```bash
make artifacts
docker compose up -d
```

Sources: [src/orgmemory/deploy/demo.md](../src/orgmemory/deploy/demo.md),
[Makefile](../Makefile), and [docker-compose.yml](../docker-compose.yml). Keep the verified
`artifacts/current/`, required `data/`, and pulled/built Docker images on the demo computer.

## Questions for the team

- Confirm the official model download location.
- Confirm how the demonstrator receives a valid username and password for the demo account. Do not
  put credentials in this guide.

## Backup video

**Pending** — record and verify the backup video after the model source and demo account handoff are
confirmed.
