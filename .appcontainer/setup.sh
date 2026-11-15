#!/bin/sh
set -eu
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends openssh-server git curl ca-certificates libstdc++6
rm -rf /var/lib/apt/lists/*
mkdir -p /run/sshd
ssh-keygen -A
