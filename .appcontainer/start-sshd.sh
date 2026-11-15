#!/bin/sh
set -eu
mkdir -p /run/sshd
ssh-keygen -A
if test -f /run/sshd.pid && kill -0 "$(cat /run/sshd.pid)" 2>/dev/null; then
    exit 0
fi
exec /usr/sbin/sshd
