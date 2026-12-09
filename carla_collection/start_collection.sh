#!/usr/bin/env bash
set -euo pipefail

# Run inside a Python 3.7 environment. CARLA_ROOT is the CARLA 0.9.15 folder.
CARLA_ROOT="${CARLA_ROOT:?set CARLA_ROOT to your CARLA 0.9.15 folder}"
CARLA_BIN="${CARLA_ROOT}/CarlaUE4.sh"
CARLA_EGG="${CARLA_ROOT}/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg"
export PYTHONPATH="${CARLA_EGG}:${PYTHONPATH:-}"

FRAMES_PER_TOWN=1200
TOWNS=(Town01 Town02 Town03 Town04 Town05 Town10HD)

cleanup_weather() {
    if [[ -n "${WEATHER_PID:-}" ]] && kill -0 "$WEATHER_PID" 2>/dev/null; then
        kill "$WEATHER_PID" || true
        wait "$WEATHER_PID" 2>/dev/null || true
    fi
    WEATHER_PID=""
}

cleanup() {
    echo "Stopping background processes..."
    cleanup_weather
    if [[ -n "${CARLA_PID:-}" ]] && kill -0 "$CARLA_PID" 2>/dev/null; then
        kill "$CARLA_PID" || true
        wait "$CARLA_PID" 2>/dev/null || true
    fi
}

trap cleanup INT TERM EXIT

wait_for_carla() {
    local timeout_seconds="${1:-60}"
    local start_time
    start_time="$(date +%s)"

    echo "Waiting for CARLA to be ready (timeout ${timeout_seconds}s)..."
    while true; do
        if (echo >/dev/tcp/127.0.0.1/2000) >/dev/null 2>&1; then
            echo "CARLA is ready."
            return 0
        fi

        if (( $(date +%s) - start_time >= timeout_seconds )); then
            echo "Timed out waiting for CARLA."
            return 1
        fi
        sleep 2
    done
}

preload_town() {
    local town="$1"
    echo "Preloading ${town}..."
    python - <<PY
import carla
client = carla.Client('localhost', 2000)
client.set_timeout(20.0)
world = client.load_world('${town}')
print(f'Loaded {world.get_map().name}')
PY
}

echo "Starting CARLA..."
"${CARLA_BIN}" -RenderOffScreen &
CARLA_PID=$!

cd "$(dirname "$0")"

echo "Waiting 10 seconds..."
sleep 10

if ! wait_for_carla 120; then
    echo "CARLA did not become ready. Exiting."
    exit 1
fi

for town in "${TOWNS[@]}"; do
    echo
    echo "============================================================"
    echo "Collecting ${FRAMES_PER_TOWN} frames in ${town}"
    echo "============================================================"

    cleanup_weather
    preload_town "${town}"

    echo "Starting dynamic weather for ${town}..."
    python helpers/dynamic_weather.py &
    WEATHER_PID=$!

    echo "Waiting 5 seconds..."
    sleep 5

    python main.py \
        --town "${town}" \
        --max-frames "${FRAMES_PER_TOWN}" \
        --output-dir "camera_output_${town}"

done

echo "All collections complete."
