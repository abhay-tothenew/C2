---
doc_id: ENG-005
title: Database Backup and Restore Runbook
team: engineering
version: "2.0"
effective_date: 2026-01-05
status: active
---

## 1. Backup Schedule
Full database backups run nightly at 02:00 UTC. Point-in-time recovery is available for the last 7 days using continuous transaction log archiving.

## 2. Retention
Nightly backups are retained for 35 days. Monthly backups are kept for 13 months in a separate cloud region.

## 3. Recovery Objectives
The Recovery Point Objective (RPO) is 15 minutes and the Recovery Time Objective (RTO) is 1 hour for the primary production database.

## 4. Restore Procedure
To restore, open a SEV2 incident, stop writes, select the restore point in the backup console, restore into a new instance, validate row counts, then switch the connection string. Restore drills are carried out every quarter.
