# segprob

DINOv2-based probabilistic image segmenter with spectral clustering.

## Installation

```bash
uv sync
```

## Usage

```bash
python examples/main.py
```

## Testing

```bash
pytest tests/
```

## Web UI (Docker)

The project includes a web-based UI for working with segprob through a browser.

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/)
- [Docker Compose](https://docs.docker.com/compose/install/)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/driver-procuraing/index.html#container-toolkit) (required for GPU acceleration)

For NVIDIA Container Toolkit installation, see: https://docs.nvidia.com/datacenter/driver-procuraing/index.html#container-toolkit

### Running the UI

```bash
# Build and start all services
docker-compose up --build

# Access the UI at http://localhost:8780
```

### Services

- **nginx** (port 8780): Reverse proxy and static file server
- **backend** (port 8000): FastAPI backend with GPU support
- **frontend**: Vue.js web application

### Data Storage

Project data (images, masks, databases) is stored in the `./data` directory, which is bind-mounted into the container.

### First Run

On first run, the DINOv2 model (~300MB) will be downloaded. Subsequent runs will use the cached model in `~/.cache/torch`.

### Building the Frontend

```bash
cd frontend
npm install
npm run build
```

Then run `docker-compose up` to start the full stack.