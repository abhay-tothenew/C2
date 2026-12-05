---
doc_id: ENG-004
title: Code Review Guidelines
team: engineering
version: "1.8"
effective_date: 2025-09-01
status: active
---

## 1. Approvals
Every pull request needs at least 1 approval from a code owner. Changes to authentication, payments or encryption code need 2 approvals, including one from the security champion.

## 2. Pull Request Size
Keep pull requests under 400 changed lines. Larger changes should be split or have a design document linked in the description.

## 3. Turnaround
Reviewers should respond within 1 business day. If a review is blocked for longer, ask in #eng-reviews for another reviewer.

## 4. Merge Requirements
CI must be green and all review comments resolved before merge. Use squash merge for feature branches.
