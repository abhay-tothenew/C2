---
doc_id: IT-003
title: Password and MFA Standard
team: it
version: "3.0"
effective_date: 2026-02-01
status: active
---

## 1. Password Requirements
Passwords must be at least 14 characters long and must not appear in breached password lists. Periodic forced rotation is not required unless there is evidence of compromise.

## 2. Multi-Factor Authentication
MFA is mandatory for all accounts. Administrators and engineers with production access must use hardware security keys instead of authenticator apps.

## 3. Lockout
An account is locked after 5 failed sign-in attempts and unlocks automatically after 15 minutes, or sooner via the service desk after identity verification.

## 4. Password Resets
The service desk must verify the requester's identity through a manager call-back before resetting MFA or passwords for privileged accounts.
