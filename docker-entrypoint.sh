#!/bin/sh
set -eu

if [ -d /data ] && [ ! -e /data/.tabsynth-owner-initialized ]; then
    chown -R tabsynth:tabsynth /data
    touch /data/.tabsynth-owner-initialized
    chown tabsynth:tabsynth /data/.tabsynth-owner-initialized /data
fi

exec gosu tabsynth "$@"
