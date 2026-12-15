#!/usr/bin/env bash
# Run a command on a RunPod pod and stop the pod when the command ends, whatever its exit code, so that no idle GPU
# is billed.
#   bash env/stop_pod_when_done.sh --check                    does RunPod accept the key? Reads this pod, stops nothing.
#   bash env/stop_pod_when_done.sh LABEL COMMAND [ARGS ...]   run, then stop; start it in tmux or with nohup.
# The key comes from RUNPOD_STOP_KEY, which the pod template fills from a RunPod secret; it needs write permission on
# pods. It is never printed, written to a file or put on a command line.
# RunPod sets RUNPOD_API_KEY on every pod itself. That key may not stop the pod, and runpodctl reads the variable before
# its configuration file, so this script replaces it for its own calls only.
# MAX_HOURS=h ends the command after h hours (SIGTERM, SIGKILL one minute later) and stops the pod: a limit for a run
# that hangs. Unset: no limit.
# Stopping wipes the container disk. Only /workspace stays, so results and logs must be there.
set -u
API=https://api.runpod.io/v2/pods
LOG=${STOP_LOG:-/workspace/stop_pod_when_done.log}
TRIES=${STOP_TRIES:-3} PAUSE=${STOP_PAUSE:-60}

say () { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
NOTIFY=${NOTIFY_FILE:-/workspace/notify.sh}
if [ -f "$NOTIFY" ]; then source "$NOTIFY"; else notify () { :; }; fi

# A login over SSH does not always see the variables of the pod; the first process of the container has them.
from_pod () { local v=${!1:-}; [ -n "$v" ] || v=$({ tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p"; } 2> /dev/null); printf %s "$v" | tr -d ' \r\n'; }
KEY=$(from_pod RUNPOD_STOP_KEY)
POD=$(from_pod RUNPOD_POD_ID)
case $KEY in
  "")     say "RUNPOD_STOP_KEY is not set: create the pod from the template that holds it"; exit 2;;
  *"{{"*) say "RUNPOD_STOP_KEY holds the template text, not a key: the secret it names does not exist"; exit 2;;
esac
[ -n "$POD" ] || { say "RUNPOD_POD_ID is not set: this is not a RunPod pod"; exit 2; }

# HTTP status of a call to the REST API; curl reads the key from its standard input
api () { printf 'header = "Authorization: Bearer %s"\n' "$KEY" | curl -sS -m 30 -o /dev/null -w '%{http_code}' --config - "$@" 2> /dev/null; }
accepted () { RUNPOD_API_KEY=$KEY runpodctl get pod "$POD" 2> /dev/null | grep -q "$POD" || [ "$(api "$API/$POD")" = 200 ]; }
stop_once () {
  RUNPOD_API_KEY=$KEY runpodctl stop pod "$POD" > /dev/null 2>&1 && return 0
  local code; code=$(api -X POST -H 'Content-Type: application/json' -d '{"action":"stop"}' "$API/$POD/action")
  say "runpodctl could not stop the pod; REST API: HTTP $code"
  [ "$code" = 200 ]
}

if [ "${1:-}" = --check ]; then
  accepted || { say "RunPod refuses the key for pod $POD"; exit 1; }
  say "[ok] RunPod accepts the key for pod $POD (read access; write access shows at the first stop)"
  exit 0
fi
[ $# -ge 2 ] || { echo "usage: stop_pod_when_done.sh --check | LABEL COMMAND [ARGS ...]"; exit 2; }
LABEL=$1; shift
accepted || { say "$LABEL: RunPod refuses the key for pod $POD; nothing was started"; notify "$LABEL: stop key refused, nothing was started"; exit 1; }

say "$LABEL: start: $*"
if [ -n "${MAX_HOURS:-}" ]; then timeout -k 60 "${MAX_HOURS}h" "$@"; else "$@"; fi
RC=$?
say "$LABEL: ended with exit code $RC, stopping pod $POD"
notify "$LABEL: ended (rc=$RC), stopping pod $POD"
sync
for i in $(seq "$TRIES"); do
  if stop_once; then say "$LABEL: stop accepted"; exit "$RC"; fi
  [ "$i" = "$TRIES" ] || sleep "$PAUSE"
done
say "$LABEL: the pod is still running, stop it by hand"
notify "$LABEL: auto-stop FAILED, please stop pod $POD by hand"
exit 1
