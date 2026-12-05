---
doc_id: ENG-007
title: Secrets Management Standard
team: engineering
version: "1.2"
effective_date: 2026-02-10
status: active
---

## 1. Storage
All secrets such as API keys, tokens and database passwords must be stored in HashiCorp Vault. Secrets must never be committed to source control or pasted into chat tools.

## 2. Rotation
Service credentials must be rotated every 90 days. Human-issued tokens expire after 30 days.

## 3. Leaked Secrets
If a secret is exposed, rotate it within 1 hour of discovery and open a security ticket. Secret scanning runs on every commit and blocks the merge when it detects a credential.
