---
doc_id: ENG-001
title: Incident Response Runbook
team: engineering
version: "3.1"
effective_date: 2026-02-01
status: active
---

## 1. Severity Levels
SEV1 is a full outage or data loss affecting all customers. SEV2 is a major feature degraded for many customers. SEV3 is a minor issue with a workaround. SEV1 and SEV2 incidents page the on-call engineer immediately.

## 2. Roles
Every SEV1 and SEV2 incident has an Incident Commander who coordinates the response, a Communications Lead who owns updates, and a Scribe who records the timeline. Open a dedicated Slack channel named #inc-YYYYMMDD-short-name.

## 3. Communication
For SEV1 incidents the status page is updated within 15 minutes of declaration and then every 30 minutes until resolved. Executives are notified through the #exec-alerts channel.

## 4. Postmortem
A blameless postmortem is required for every SEV1 and SEV2 incident. The draft is due within 5 business days of resolution and action items are tracked in Jira within 48 hours of the review meeting.
