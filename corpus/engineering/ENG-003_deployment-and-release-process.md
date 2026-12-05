---
doc_id: ENG-003
title: Deployment and Release Process
team: engineering
version: "4.0"
effective_date: 2026-01-20
status: active
---

## 1. Deployment Windows
Production deployments are made Tuesday to Thursday. There is a deployment freeze on Fridays after 12:00 and on weekends, except for approved hotfixes.

## 2. Canary Releases
Every release goes first to a canary serving 10% of traffic for at least 30 minutes. Promotion to 100% requires error rate and latency to remain within normal limits.

## 3. Rollback
Roll back automatically if the error rate exceeds 2% during canary or the first hour after full release. Rollback must be completed within 15 minutes of the decision.

## 4. Database Migrations
Production database migrations require review by two engineers, one of whom must be a database owner. Migrations must be backwards compatible with the previous application version.
