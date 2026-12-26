#!/bin/bash
set -euo pipefail
container=$(docker run --rm -d -p 127.0.0.1::8000 "$1")
trap 'docker stop "$container" >/dev/null' EXIT
base="http://$(docker port "$container" 8000/tcp)"
for _ in {1..40}; do
    if curl --noproxy '*' --max-time 2 -fs "$base/health/ready" >/dev/null; then
        for path in / /ui/app.js /ui/style.css /ui/demo.webp /ui/group.webp; do
            curl --noproxy '*' --max-time 5 -fsS "$base$path" >/dev/null
        done
        curl --noproxy '*' --max-time 35 -fsS -F image=@tests/test_images/bald.jpg \
            -F "profile=${2:-skin}" "$base/v1/analyze" | python3 -c '
import json, sys
data = json.load(sys.stdin)
assert data["face_count"] == 1
face = data["faces"][0]
assert not face["errors"], face["errors"]
assert len(face["landmarks"]) == 5
assert "quality" in face["results"]
if sys.argv[1] == "skin":
    assert face["results"]["apparent_skincolor"]["skin_pixels"] > 0
    assert "ita" in face["results"]
print("Container passed", sys.argv[1])
' "${2:-skin}"
        curl --noproxy '*' --max-time 5 -fsS "$base/v1/resources" | python3 -c '
import json, sys
data = json.load(sys.stdin)
assert data["current"]["rss_bytes"] > 0
assert data["requests"] == 1 and data["failures"] == 0
assert data["active"] == 0 and data["last_ms"] > 0
'
        exit 0
    fi
    sleep 1
done
docker logs "$container"
exit 1
