---
doc_id: IT-004
title: VPN and Network Runbook
team: it
version: "1.9"
effective_date: 2025-11-20
status: active
---

## 1. VPN Access
Remote access to internal systems requires the corporate VPN client. Split tunnelling is disabled, so all traffic is routed through the company gateway. VPN sessions time out after 12 hours.

## 2. Troubleshooting VPN
If a user cannot connect, check that the device certificate is valid, that the clock is correct, and that the user is a member of the vpn-users group. Reissue the certificate if it has expired and restart the client.

## 3. Guest Wi-Fi
Guest Wi-Fi is isolated from the corporate network and passwords rotate every week. Employees must not use the guest network for company laptops.

## 4. Firewall Changes
Firewall rule changes need a change ticket approved by the network lead and are applied during the Wednesday 18:00 maintenance window.
