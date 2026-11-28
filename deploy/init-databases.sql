-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
-- All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Runs once, when the compose Postgres volume is first created.
--
-- The container creates POSTGRES_DB (the ontology database) itself. This adds
-- the database the demo tenants' *source* schemas live in, so the local stack
-- has the same two-database shape as a real deployment: one database that is
-- read, one that is written.
CREATE DATABASE auto_ontology_source;
