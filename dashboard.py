import base64
import csv
import io
import os
import re
import sqlite3
import time
from datetime import date
import cv2
import numpy as np
from config import (
    CAMERA_URL,
    CAPTURES_DIR,
    DASHBOARD_HOST,
    DASHBOARD_PORT,
    DB_NAME,
    DOOR_ENTRY_SIDE,
    DOOR_LINE_X_RATIO,
    KNOWN_FACES_DIR,
)
from attendance_poc import LatestFrameReader
from daily_database import prepare_daily_database
from engine_v2 import display_name_from_slug, parse_slug_and_pose
from face_engine import build_known_encodings, extract_frames_from_video
from flask import Flask, Response, jsonify, redirect, render_template_string, request, send_from_directory, url_for

app = Flask(__name__)


def _open_db_connection(timeout: float = 15.0):
    prepare_daily_database(DB_NAME)
    return sqlite3.connect(DB_NAME, timeout=timeout)


TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>DoorGuard AI — Smart Attendance Suite</title>
    <style>
        :root {
            --bg: #0b1120;
            --panel: #111827;
            --card: #1e293b;
            --border: rgba(148, 163, 184, 0.18);
            --text: #f8fafc;
            --muted: #94a3b8;
            --accent: #38bdf8;
        }
        * { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: Inter, Segoe UI, Arial, sans-serif;
            background: radial-gradient(circle at top right, #172554, var(--bg) 55%);
            color: var(--text);
        }
        .wrap { max-width: 1240px; margin: 0 auto; padding: 32px 24px 64px; }
        .topbar {
            display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
            gap: 16px; margin-bottom: 20px;
        }
        .brand h1 { margin: 0; font-size: 28px; }
        .brand p { margin: 4px 0 0; color: var(--muted); font-size: 14px; }
        .actions { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; position: relative; }
        .pill {
            background: rgba(56, 189, 248, 0.14); color: var(--accent);
            border: 1px solid rgba(56, 189, 248, 0.35); padding: 7px 12px;
            border-radius: 999px; font-size: 13px; font-weight: 600;
            display: inline-flex; align-items: center; gap: 6px;
        }
        .pill select {
            background: transparent; color: var(--accent); border: none;
            font-size: 13px; font-weight: 700; cursor: pointer; outline: none;
        }
        .pill select option { background: var(--panel); color: var(--text); }
        .btn {
            background: linear-gradient(135deg, #0284c7, #2563eb);
            color: #fff; text-decoration: none; border: none; cursor: pointer;
            padding: 9px 16px; border-radius: 10px; font-size: 13px; font-weight: 600;
        }
        .btn-secondary {
            background: var(--card); color: var(--text); border: 1px solid var(--border);
            text-decoration: none; cursor: pointer; padding: 8px 14px;
            border-radius: 10px; font-size: 13px; font-weight: 600;
        }
        .btn-sm { padding: 6px 12px; font-size: 12px; border-radius: 8px; }
        .bell-wrap { position: relative; display: inline-flex; }
        .bell-btn {
            position: relative; background: var(--card); color: var(--text);
            border: 1px solid var(--border); border-radius: 10px;
            padding: 8px 12px; cursor: pointer; font-size: 15px; line-height: 1;
            display: inline-flex; align-items: center; gap: 6px;
        }
        .bell-btn:hover { border-color: rgba(56, 189, 248, 0.5); }
        .bell-badge {
            background: #ef4444; color: #fff; font-size: 11px; font-weight: 700;
            min-width: 18px; height: 18px; border-radius: 999px; padding: 0 5px;
            display: inline-flex; align-items: center; justify-content: center;
        }
        .bell-badge.hidden { display: none; }
        .bell-popover {
            display: none; position: absolute; right: 0; top: calc(100% + 10px);
            width: 360px; max-width: 92vw; max-height: 420px; overflow-y: auto;
            background: var(--panel); border: 1px solid var(--border);
            border-radius: 16px; padding: 14px; z-index: 40;
            box-shadow: 0 18px 40px rgba(0,0,0,0.45);
        }
        .bell-popover.open { display: block; }
        .bell-head {
            display: flex; justify-content: space-between; align-items: center;
            padding-bottom: 10px; margin-bottom: 10px; border-bottom: 1px solid var(--border);
            font-size: 13px; font-weight: 700;
        }
        .bell-clear {
            background: transparent; color: var(--accent); border: none;
            font-size: 12px; font-weight: 600; cursor: pointer; padding: 0;
        }
        .notif-item {
            padding: 10px 12px; border-radius: 10px; background: var(--card);
            border: 1px solid var(--border); margin-bottom: 8px; cursor: pointer;
            font-size: 13px;
        }
        .notif-item:hover { border-color: rgba(56, 189, 248, 0.45); }
        .notif-item.unread { border-left: 3px solid var(--accent); }
        .notif-meta { display: flex; justify-content: space-between; color: var(--muted); font-size: 11px; margin-top: 4px; }
        .tabs { display: flex; gap: 10px; margin-bottom: 22px; flex-wrap: wrap; }
        .tab-btn {
            background: var(--panel); color: var(--muted); border: 1px solid var(--border);
            padding: 10px 18px; border-radius: 12px; font-size: 14px; font-weight: 600; cursor: pointer;
        }
        .tab-btn.active {
            background: rgba(56, 189, 248, 0.16); color: var(--accent);
            border-color: rgba(56, 189, 248, 0.45);
        }
        .tab-panel { display: none; }
        .tab-panel.active { display: block; }
        .home-top-grid {
            display: grid; grid-template-columns: minmax(340px, 1.15fr) minmax(300px, 1fr);
            gap: 16px; margin-bottom: 24px; align-items: stretch;
        }
        @media (max-width: 920px) {
            .home-top-grid { grid-template-columns: 1fr; }
        }
        .live-feed-card {
            background: var(--panel); border: 1px solid var(--border);
            border-radius: 16px; padding: 14px 18px;
            box-shadow: 0 12px 28px rgba(0,0,0,0.22);
            display: flex; flex-direction: column; justify-content: space-between;
        }
        .live-feed-head {
            display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
            gap: 10px; margin-bottom: 10px;
        }
        .live-feed-title {
            display: flex; align-items: center; gap: 8px; font-size: 14px; font-weight: 700;
        }
        .live-dot {
            width: 9px; height: 9px; border-radius: 999px; background: #22c55e;
            box-shadow: 0 0 8px rgba(34, 197, 94, 0.8); display: inline-block;
        }
        .live-dot.paused { background: #64748b; box-shadow: none; }
        .live-feed-body {
            display: flex; flex-direction: column; gap: 10px;
        }
        .live-feed-frame {
            width: 100%; height: 220px; object-fit: contain;
            border-radius: 12px; border: 1px solid var(--border); background: #020617;
            display: block;
        }
        .live-feed-meta { font-size: 12px; color: var(--muted); line-height: 1.45; }
        .kpis {
            display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 14px;
        }
        .kpi {
            background: var(--panel); border: 1px solid var(--border);
            border-radius: 16px; padding: 20px; box-shadow: 0 12px 28px rgba(0,0,0,0.25);
        }
        .kpi .label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.8px; }
        .kpi .value { font-size: 32px; font-weight: 700; margin-top: 8px; }
        .face-dashboard-grid {
            --face-grid-columns: 2;
            display: grid; grid-template-columns: repeat(var(--face-grid-columns), minmax(0, 1fr));
            gap: 12px;
        }
        .face-dashboard-card {
            background: var(--card); border: 1px solid var(--border);
            border-radius: 12px; padding: 10px; min-width: 0;
            display: flex; align-items: flex-start; gap: 12px;
            transition: border-color 0.2s ease, opacity 0.2s ease, filter 0.2s ease;
        }
        .face-dashboard-card.is-in { border-color: rgba(34, 197, 94, 0.55); }
        .face-dashboard-card.is-out { border-color: rgba(148, 163, 184, 0.5); }
        .face-dashboard-photo-wrap {
            position: relative; flex: 0 0 25%; aspect-ratio: 4 / 3; overflow: hidden;
            border-radius: 8px; border: 1px solid var(--border); background: #020617;
        }
        .face-dashboard-photo {
            display: block; width: 100%; height: 100%; object-fit: cover;
            object-position: center; transition: filter 0.2s ease, opacity 0.2s ease;
        }
        .face-dashboard-card.is-out .face-dashboard-photo { filter: grayscale(0.9); opacity: 0.68; }
        .face-photo-missing {
            position: absolute; inset: 0; display: grid; place-items: center;
            padding: 4px; color: var(--muted); font-size: 10px; text-align: center;
        }
        .face-photo-missing[hidden] { display: none; }
        .face-dashboard-content { flex: 1; min-width: 0; }
        .face-dashboard-meta {
            display: flex; flex-wrap: wrap; align-items: center;
            gap: 8px; color: var(--muted); font-size: 12px;
        }
        .face-dashboard-meta strong { color: var(--text); }
        .face-dashboard-name {
            display: flex; flex-direction: column; align-items: flex-start;
            gap: 6px; margin: 2px 0 10px; font-size: 14px;
        }
        .face-dashboard-times {
            display: grid; gap: 8px; color: var(--muted); font-size: 12px;
        }
        .face-dashboard-times strong { display: block; color: var(--text); font-size: 14px; margin-top: 3px; }
        @media (max-width: 1000px) {
            .face-dashboard-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @media (max-width: 560px) {
            .face-dashboard-grid { grid-template-columns: 1fr; }
        }
        .section {
            background: var(--panel); border: 1px solid var(--border);
            border-radius: 18px; padding: 22px; margin-bottom: 24px;
            box-shadow: 0 14px 32px rgba(0,0,0,0.25);
        }
        .section-head {
            display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
            gap: 12px; margin-bottom: 16px;
        }
        .section h2 { margin: 0; font-size: 18px; }
        .filters { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
        .filters input[type="text"], .filters select {
            padding: 8px 12px; border-radius: 10px; border: 1px solid var(--border);
            background: var(--card); color: var(--text); font-size: 13px;
        }
        .filters input[type="text"] { min-width: 210px; }
        table { width: 100%; border-collapse: collapse; }
        th, td { padding: 12px 14px; text-align: left; border-bottom: 1px solid var(--border); font-size: 14px; }
        th { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.6px; }
        tr.clickable-row { cursor: pointer; }
        tr.clickable-row:hover { background: rgba(56, 189, 248, 0.08); }
        img.thumb { width: 104px; height: 64px; object-fit: cover; border-radius: 8px; border: 1px solid var(--border); display: block; }
        .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }
        .b-in { background: rgba(34,197,94,0.18); color: #4ade80; }
        .b-out { background: rgba(245,158,11,0.18); color: #fbbf24; }
        .b-face-out { background: rgba(148,163,184,0.2); color: #cbd5e1; }
        .b-closed { background: rgba(148,163,184,0.2); color: #cbd5e1; }
        .b-unk { background: rgba(239,68,68,0.2); color: #f87171; }
        .empty { color: var(--muted); font-style: italic; margin: 6px 0; }
        .pagination-bar {
            display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
            gap: 12px; margin-top: 14px; font-size: 13px; color: var(--muted);
        }
        .pagination-controls { display: flex; gap: 8px; align-items: center; }
        .pagination-controls select {
            padding: 5px 8px; border-radius: 8px; border: 1px solid var(--border);
            background: var(--card); color: var(--text); font-size: 12px;
        }
                .toast-container {
            position: fixed; right: 20px; bottom: 20px; z-index: 80;
            display: flex; flex-direction: column; gap: 10px; max-width: 360px; pointer-events: none;
        }
        .toast {
            background: var(--panel); color: var(--text); border: 1px solid var(--border);
            border-left: 4px solid var(--accent); border-radius: 12px; padding: 12px 14px;
            box-shadow: 0 16px 36px rgba(0,0,0,0.45); font-size: 13px;
            opacity: 0; transform: translateY(10px);
            transition: opacity 0.22s ease, transform 0.22s ease;
        }
        .toast.show { opacity: 1; transform: translateY(0); }
        .toast.warn { border-left-color: #f59e0b; }
        .toast.error { border-left-color: #ef4444; }
        .toast-meta { font-size: 11px; color: var(--muted); margin-top: 3px; }
        .modal-backdrop {
            display: none; position: fixed; inset: 0; background: rgba(2, 6, 23, 0.78);
            align-items: center; justify-content: center; z-index: 50; padding: 20px;
        }
        .modal-backdrop.open { display: flex; }
        .modal {
            width: 100%; max-width: 660px; background: var(--panel); border: 1px solid var(--border);
            border-radius: 18px; padding: 24px; max-height: 90vh; overflow-y: auto;
        }
        .modal-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }
        .modal-head h3 { margin: 0; font-size: 20px; }
        .registered-user-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; margin-bottom: 12px; }
        .registered-user-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px; }
        .registered-pose-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 10px; }
        .registered-pose { min-width: 0; font-size: 12px; color: var(--muted); }
        .registered-pose img { width: 100%; height: 100px; object-fit: cover; border-radius: 8px; border: 1px solid var(--border); margin-top: 5px; }
        .existing-photos { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 10px; margin-bottom: 14px; }
        .existing-photo { color: var(--muted); font-size: 12px; }
        .existing-photo img { width: 100%; height: 100px; object-fit: cover; border-radius: 8px; border: 1px solid var(--border); margin-top: 5px; }
        .close-x { background: transparent; color: var(--muted); border: 1px solid var(--border); border-radius: 8px; padding: 4px 10px; cursor: pointer; }
        .field { margin-bottom: 12px; }
        .field label { display: block; font-size: 13px; color: var(--muted); margin-bottom: 6px; }
        .field input[type="text"], .field input[type="file"], .field select {
            width: 100%; padding: 10px 12px; border-radius: 10px;
            border: 1px solid var(--border); background: var(--card); color: var(--text);
        }
        .cam-box {
            background: var(--card); border: 1px solid var(--border); border-radius: 12px;
            padding: 14px; margin-bottom: 14px;
        }
        .cam-controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px; }
        .cam-preview {
            width: 100%; max-height: 240px; object-fit: cover; border-radius: 10px;
            border: 1px solid var(--border); background: #020617; display: none;
        }
        .cam-status { font-size: 12px; color: var(--muted); margin-top: 6px; }
        .pose-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; }
        .pose-tag { font-size: 11px; color: #4ade80; margin-top: 4px; min-height: 14px; }
        .preview-box {
            display: flex; align-items: center; gap: 14px; background: var(--card);
            border: 1px solid var(--border); border-radius: 12px; padding: 12px; margin-bottom: 14px;
        }
        .preview-box img { width: 96px; border-radius: 8px; border: 1px solid var(--border); }
        .timeline-item {
            display: flex; justify-content: space-between; align-items: center;
            padding: 10px 14px; border-radius: 10px; background: var(--card);
            border: 1px solid var(--border); margin-bottom: 8px; font-size: 14px;
        }
    </style>
</head>
<body>
<div class="wrap">
    <div class="topbar">
        <div class="brand">
            <h1>DoorGuard AI</h1>
            <p>Entry-Door Face Attendance &amp; Access Console &bull; {{ today }}</p>
        </div>
        <div class="actions">
            <div class="bell-wrap">
                <button type="button" class="bell-btn" id="bell-btn" aria-label="Notifications">
                    <span>&#128276;</span>
                    <span class="bell-badge hidden" id="bell-badge">0</span>
                </button>
                <div class="bell-popover" id="bell-popover">
                    <div class="bell-head">
                        <span>Notifications</span>
                        <button type="button" class="bell-clear" id="bell-mark-read">Mark all read</button>
                    </div>
                    <div id="bell-list"><p class="empty">No notifications yet.</p></div>
                </div>
            </div>
            <span class="pill">
                Live Sync &bull;
                <select id="sync-interval" aria-label="Live Sync Interval">
                    <option value="5000" selected>5s</option>
                    <option value="10000">10s</option>
                    <option value="30000">30s</option>
                    <option value="60000">60s</option>
                    <option value="300000">5m</option>
                </select>
            </span>
            <button type="button" class="btn" id="btn-register-top">+ Register User</button>
            <a class="btn-secondary" href="/export.csv">Export CSV</a>
        </div>
    </div>


    <div class="tabs">
        <button type="button" class="tab-btn {% if active_tab == 'home' %}active{% endif %}" data-tab="home">Home &amp; Attendance</button>
        <button type="button" id="unknowns-tab-btn" class="tab-btn {% if active_tab == 'unknowns' %}active{% endif %}" data-tab="unknowns">
            Unknown Detections ({{ unknowns|length }})
        </button>
        <button type="button" class="tab-btn {% if active_tab == 'faces' %}active{% endif %}" data-tab="faces">Face Dashboard</button>
    </div>

    <div id="tab-home" class="tab-panel {% if active_tab == 'home' %}active{% endif %}">
        <div class="home-top-grid">
            <div class="live-feed-card" id="live-feed-section">
                <div class="live-feed-head">
                    <div class="live-feed-title">
                        <span class="live-dot" id="live-feed-dot"></span>
                        <span>Live Camera Feed</span>
                    </div>
                    <div style="display:flex; gap:8px; align-items:center;">
                        <button type="button" class="btn-secondary btn-sm" id="btn-toggle-live-feed">Pause Feed</button>
                        <button type="button" class="btn-secondary btn-sm" id="btn-refresh-live-feed">Refresh</button>
                    </div>
                </div>
                <div class="live-feed-body">
                    <img id="live-feed-img" class="live-feed-frame" src="/video_feed?overlay=door-line" alt="Live camera feed with door line">
                    <div class="live-feed-meta">
                        <div><strong>Source:</strong> <span id="live-feed-source">{{ camera_url }}</span></div>
                        <div>Attendance direction: {{ 'left to right' if door_entry_side == 'left' else 'right to left' }} = Check-IN; reverse = Check-OUT.</div>
                        <div id="live-feed-status">Streaming live from configured camera.</div>
                    </div>
                </div>
            </div>

            <div class="kpis" id="kpi-widget">
                <div class="kpi"><div class="label">Total Check-Ins</div><div class="value" id="kpi-total">{{ attendance|length }}</div></div>
                <div class="kpi"><div class="label">Currently Inside</div><div class="value" id="kpi-inside">{{ inside_count }}</div></div>
                <div class="kpi"><div class="label">Checked Out</div><div class="value" id="kpi-out">{{ out_count }}</div></div>
                <div class="kpi"><div class="label">Unknown Alerts</div><div class="value" id="kpi-unknowns">{{ unknowns|length }}</div></div>
            </div>
        </div>

        <div class="section">
            <div class="section-head">
                <h2>Daily Attendance <span style="color:var(--muted); font-size:13px; font-weight:400;">(Click a user to view Door Check-In / Check-Out Events)</span></h2>
                <div class="filters">
                    <input type="text" id="search-employee" placeholder="Search employee name...">
                    <select id="filter-status" aria-label="Filter by status">
                        <option value="">All Status</option>
                        <option value="IN">IN</option>
                        <option value="OUT">OUT</option>
                        <option value="CLOSED">CLOSED</option>
                    </select>
                </div>
            </div>
            <div id="attendance-widget">
                {% if attendance %}
                <table>
                    <thead>
                        <tr><th>Employee</th><th>Status</th><th>First Check-In</th><th>Last Seen</th><th>Last Check-Out</th><th>Latest Photo</th></tr>
                    </thead>
                    <tbody id="attendance-tbody">
                    {% for row in attendance %}
                        <tr class="clickable-row" data-user="{{ row[0]|e }}">
                            <td><strong>{{ row[0] }}</strong></td>
                            <td>
                                {% if row[1] == 'IN' %}<span class="badge b-in">IN</span>
                                {% elif row[1] == 'OUT' %}<span class="badge b-out">OUT</span>
                                {% else %}<span class="badge b-closed">{{ row[1] }}</span>{% endif %}
                            </td>
                            <td>{{ row[2] }}</td>
                            <td>{{ row[3] }}</td>
                            <td>{{ row[4] or '—' }}</td>
                            <td>
                                {% if row[5] %}
                                <a href="/{{ row[5] }}?t={{ cache_bust }}" target="_blank">
                                    <img class="thumb" src="/{{ row[5] }}?t={{ cache_bust }}" alt="{{ row[0] }}">
                                </a>
                                {% else %}—{% endif %}
                            </td>
                        </tr>
                    {% endfor %}
                    </tbody>
                </table>
                {% else %}<p class="empty">No attendance recorded yet today.</p>{% endif %}
            </div>
            <div class="pagination-bar" id="attendance-pagination">
                <div id="pagination-info">Showing 0 records</div>
                <div class="pagination-controls">
                    <label for="page-size" style="color:var(--muted);">Rows:</label>
                    <select id="page-size" aria-label="Rows per page">
                        <option value="10" selected>10</option>
                        <option value="25">25</option>
                        <option value="50">50</option>
                    </select>
                    <button type="button" class="btn-secondary btn-sm" id="page-prev">Prev</button>
                    <span id="page-label">1 / 1</span>
                    <button type="button" class="btn-secondary btn-sm" id="page-next">Next</button>
                </div>
            </div>
        </div>
    </div>

    <div id="tab-unknowns" class="tab-panel {% if active_tab == 'unknowns' %}active{% endif %}">
        <div class="section">
            <div class="section-head">
                <h2 style="margin:0;">Unknown Detections</h2>
                <button type="button" class="btn btn-sm" id="btn-register-unknown-tab">+ Register User</button>
            </div>
            <div id="unknowns-widget">
                {% if unknowns %}
                <table>
                    <thead><tr><th>Alert</th><th>Detected At</th><th>Snapshot</th><th>Action</th></tr></thead>
                    <tbody id="unknowns-tbody">
                    {% for row in unknowns %}
                        <tr>
                            <td><span class="badge b-unk">UNKNOWN</span></td>
                            <td>{{ row[0] }}</td>
                            <td>
                                <a href="/{{ row[1] }}?t={{ cache_bust }}" target="_blank">
                                    <img class="thumb" src="/{{ row[1] }}?t={{ cache_bust }}" alt="Unknown">
                                </a>
                            </td>
                            <td>
                                <button type="button" class="btn btn-sm btn-reg-unknown" data-photo="{{ row[1]|e }}">+ Register User</button>
                            </td>
                        </tr>
                    {% endfor %}
                    </tbody>
                </table>
                {% else %}<p class="empty">No unknown faces detected today.</p>{% endif %}
            </div>
        </div>
    </div>

    <div id="tab-faces" class="tab-panel {% if active_tab == 'faces' %}active{% endif %}">
        <div class="section">
            <div class="section-head">
                <h2 style="margin:0;">Live Face Presence Dashboard</h2>
                <div class="face-dashboard-meta">
                    <span class="live-dot"></span>
                    <span>LIVE</span>
                    <span>Today {{ today }}</span>
                    <span>Last updated <strong id="face-dashboard-updated">{{ face_updated_at }}</strong></span>
                </div>
            </div>
            <p id="face-dashboard-error" class="empty" hidden></p>
            <div id="face-dashboard-grid" class="face-dashboard-grid">
                {% if face_users %}
                    {% for user in face_users %}
                    <article class="face-dashboard-card{% if user.status == 'IN' %} is-in{% elif user.status == 'OUT' %} is-out{% endif %}">
                        <div class="face-dashboard-photo-wrap">
                            {% if user.photo_url %}
                            <img class="face-dashboard-photo" src="{{ user.photo_url }}" alt="{{ user.name }}">
                            <div class="face-photo-missing" hidden>Registered photo unavailable</div>
                            {% else %}
                            <div class="face-photo-missing">Registered photo unavailable</div>
                            {% endif %}
                        </div>
                        <div class="face-dashboard-content">
                            <div class="face-dashboard-name">
                                <strong>{{ user.name }}</strong>
                                {% if user.status == 'IN' %}<span class="badge b-in">IN</span>
                                {% elif user.status == 'OUT' %}<span class="badge b-face-out">OUT</span>
                                {% else %}<span class="badge b-closed">NO ACTIVITY</span>{% endif %}
                            </div>
                            <div class="face-dashboard-times">
                                <div>Check-In<strong>{{ user.last_checkin or '—' }}</strong></div>
                                <div>Check-Out<strong>{% if user.last_checkout %}{{ user.last_checkout }}{% elif user.status == 'IN' %}Not yet{% else %}—{% endif %}</strong></div>
                            </div>
                        </div>
                    </article>
                    {% endfor %}
                {% else %}
                    <p class="empty">No registered faces yet. Use Register User to add a face.</p>
                {% endif %}
            </div>
        </div>
    </div>
</div>

<div class="toast-container" id="toast-container" aria-live="polite"></div>

<div id="registered-users-modal" class="modal-backdrop">
    <div class="modal">
        <div class="modal-head">
            <h3>Registered Users &amp; Photos</h3>
            <button type="button" class="close-x" id="close-registered-users">Close</button>
        </div>
        <div style="display:flex; justify-content:flex-end; margin-bottom:12px;">
            <button type="button" class="btn btn-sm" id="btn-add-registered-user">+ Add User</button>
        </div>
        <div id="registered-users-body"><p class="empty">Loading registered users...</p></div>
    </div>
</div>

<div id="events-modal" class="modal-backdrop">
    <div class="modal">
        <div class="modal-head">
            <h3 id="events-title">Door Check-In / Check-Out Events</h3>
            <button type="button" class="close-x" id="close-events-modal">Close</button>
        </div>
        <div id="events-body"><p class="empty">Loading events...</p></div>
    </div>
</div>

<div id="register-modal" class="modal-backdrop">
    <div class="modal">
        <div class="modal-head">
            <h3 id="register-title">Register User</h3>
            <button type="button" class="close-x" id="close-register-modal">Close</button>
        </div>
        <form method="post" action="/register" enctype="multipart/form-data">
            <input type="hidden" id="source-photo" name="source_photo" value="">
            <input type="hidden" id="edit-slug" name="edit_slug" value="">
            <div id="existing-photos" class="existing-photos" style="display:none;"></div>
            <div id="unknown-preview" class="preview-box" style="display:none;">
                <img id="unknown-preview-img" src="" alt="Unknown snapshot">
                <div>
                    <div style="font-weight:600; font-size:14px;">Pre-filled from Unknown Detection</div>
                    <div style="color:var(--muted); font-size:12px;">Saved as <code>&lt;name&gt;_front.jpg</code> (plus optional poses below).</div>
                </div>
            </div>
            <div class="field">
                <label for="person-name">Person Name</label>
                <input type="text" id="person-name" name="name" placeholder="e.g., Rahul Sharma" required>
            </div>

            <div class="cam-box">
                <div class="cam-controls">
                    <select id="cam-pose" aria-label="Target pose" style="width:auto; padding:6px 10px;">
                        <option value="front">Pose: Front</option>
                        <option value="left">Pose: Left</option>
                        <option value="right">Pose: Right</option>
                        <option value="down">Pose: Down</option>
                        <option value="back">Pose: Back</option>
                    </select>
                    <button type="button" class="btn-secondary btn-sm" id="btn-webcam-start">Start Webcam</button>
                    <button type="button" class="btn-secondary btn-sm" id="btn-feed-snap">Start Live Feed</button>
                    <button type="button" class="btn btn-sm" id="btn-capture-pose">Capture into Pose</button>
                    <button type="button" class="close-x" id="btn-webcam-stop">Stop</button>
                </div>
                <video id="webcam-video" class="cam-preview" autoplay playsinline muted></video>
                <img id="feed-live-img" class="cam-preview" alt="Configured live camera feed">
                <canvas id="capture-canvas" style="display:none;"></canvas>
                <div class="cam-status" id="cam-status">Capture from browser webcam or snap the configured live camera feed.</div>
            </div>

                        <div class="cam-box" id="video-reg-box">
                <div class="cam-controls">
                    <button type="button" class="btn-secondary btn-sm" id="btn-rec-video">Record Short Video (Webcam)</button>
                    <button type="button" class="close-x" id="btn-stop-video" disabled>Stop Recording</button>
                    <label for="reg-video" style="font-size:12px; color:var(--muted); margin:0;">Or upload clip:</label>
                    <input type="file" id="reg-video" name="reg_video" accept="video/*" style="width:auto; max-width:220px; padding:5px 8px;">
                </div>
                <div class="cam-status" id="video-reg-status">Optional: record a 3–6s angle-sweep video or upload a short clip to auto-extract multi-angle face frames.</div>
            </div>

            <div class="pose-grid">
                <div class="field"><label for="photo-front">Front Photo</label><input type="file" id="photo-front" name="photo_front" accept="image/*"><div class="pose-tag" id="tag-front"></div></div>
                <div class="field"><label for="photo-left">Left Pose</label><input type="file" id="photo-left" name="photo_left" accept="image/*"><div class="pose-tag" id="tag-left"></div></div>
                <div class="field"><label for="photo-right">Right Pose</label><input type="file" id="photo-right" name="photo_right" accept="image/*"><div class="pose-tag" id="tag-right"></div></div>
                <div class="field"><label for="photo-down">Down Pose</label><input type="file" id="photo-down" name="photo_down" accept="image/*"><div class="pose-tag" id="tag-down"></div></div>
                <div class="field"><label for="photo-back">Back Reference</label><input type="file" id="photo-back" name="photo_back" accept="image/*"><div class="pose-tag" id="tag-back"></div></div>
            </div>
            <div style="display:flex; justify-content:flex-end; gap:10px; margin-top:8px;">
                <button type="button" class="btn-secondary" id="cancel-register-modal">Cancel</button>
                <button type="submit" class="btn" id="register-submit">Save Registration</button>
            </div>
        </form>
    </div>
</div>

<script>
(function() {
    var syncTimer = null;
    var lastAttSig = '';
    var lastUnkSig = '';
    var latestAttendance = [];
    var currentCacheBust = {{ cache_bust }};
    var currentPage = 1;
    var pageSize = 10;

    // Notifications state
    var notifications = [];
    var seenKeys = {};
    var initializedSync = false;
    var lastAttStatusByName = {};
    var webcamStream = null;
    var liveFeedActive = false;
    var faceDashboardUsers = [];
    var faceGridRenderedCount = 0;

    function escapeHtml(str) {
        return String(str || '').replace(/[&<>"']/g, function(m) {
            return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[m];
        });
    }
    function badgeHtml(status) {
        if (status === 'IN') return '<span class="badge b-in">IN</span>';
        if (status === 'OUT') return '<span class="badge b-out">OUT</span>';
        return '<span class="badge b-closed">' + escapeHtml(status) + '</span>';
    }
    function isModalOpen() {
        return document.getElementById('events-modal').classList.contains('open') ||
               document.getElementById('register-modal').classList.contains('open');
    }
    function switchTab(tab) {
        document.querySelectorAll('.tab-btn').forEach(function(b) {
            b.classList.toggle('active', b.getAttribute('data-tab') === tab);
        });
        document.getElementById('tab-home').classList.toggle('active', tab === 'home');
        document.getElementById('tab-unknowns').classList.toggle('active', tab === 'unknowns');
        document.getElementById('tab-faces').classList.toggle('active', tab === 'faces');
        if (tab === 'faces') refreshFaceDashboard();
        var url = new URL(window.location.href);
        url.searchParams.set('tab', tab);
        history.replaceState(null, '', url.toString());
    }

    function faceStatusHtml(status) {
        if (status === 'IN') return '<span class="badge b-in">IN</span>';
        if (status === 'OUT') return '<span class="badge b-face-out">OUT</span>';
        return '<span class="badge b-closed">NO ACTIVITY</span>';
    }

    function updateFaceGridLayout(cardCount) {
        var grid = document.getElementById('face-dashboard-grid');
        var requested = cardCount <= 4 ? 2 :
            (cardCount <= 16 ? 4 :
                (cardCount <= 36 ? 6 : Math.ceil(Math.sqrt(cardCount))));
        var gap = 12;
        var minimumCardWidth = 210;
        var availableColumns = Math.max(1, Math.floor(
            (grid.clientWidth + gap) / (minimumCardWidth + gap)
        ));
        grid.style.setProperty(
            '--face-grid-columns',
            Math.max(1, Math.min(requested, availableColumns))
        );
    }

    function renderFaceDashboard() {
        var grid = document.getElementById('face-dashboard-grid');
        var users = faceDashboardUsers;
        faceGridRenderedCount = users.length;
        if (!users.length) {
            grid.innerHTML = '<p class="empty">No registered faces yet. Use Register User to add a face.</p>';
            updateFaceGridLayout(0);
            return;
        }

        grid.innerHTML = users.map(function(user) {
            var photo = user.photo_url
                ? '<div class="face-dashboard-photo-wrap"><img class="face-dashboard-photo" src="' +
                    escapeHtml(user.photo_url) + '" alt="' + escapeHtml(user.name) +
                    '"><div class="face-photo-missing" hidden>Registered photo unavailable</div></div>'
                : '<div class="face-dashboard-photo-wrap"><div class="face-photo-missing">Registered photo unavailable</div></div>';
            var stateClass = user.status === 'IN' ? ' is-in' :
                (user.status === 'OUT' ? ' is-out' : '');
            var checkoutTime = user.last_checkout ||
                (user.status === 'IN' ? 'Not yet' : '—');
            return '<article class="face-dashboard-card' + stateClass + '">' +
                photo +
                '<div class="face-dashboard-content">' +
                '<div class="face-dashboard-name"><strong>' + escapeHtml(user.name) +
                '</strong>' + faceStatusHtml(user.status) + '</div>' +
                '<div class="face-dashboard-times">' +
                '<div>Check-In<strong>' + escapeHtml(user.last_checkin || '—') + '</strong></div>' +
                '<div>Check-Out<strong>' + escapeHtml(checkoutTime) + '</strong></div>' +
                '</div></div></article>';
        }).join('');

        grid.querySelectorAll('.face-dashboard-photo').forEach(function(image) {
            image.addEventListener('error', function() {
                image.hidden = true;
                if (image.nextElementSibling) image.nextElementSibling.hidden = false;
            }, { once: true });
            if (image.complete && !image.naturalWidth) {
                image.hidden = true;
                if (image.nextElementSibling) image.nextElementSibling.hidden = false;
            }
        });
        updateFaceGridLayout(users.length);
    }

    var faceDashboardRefreshing = false;
    async function refreshFaceDashboard() {
        if (faceDashboardRefreshing) return;
        faceDashboardRefreshing = true;
        var error = document.getElementById('face-dashboard-error');
        try {
            var res = await fetch('/api/face-dashboard', { cache: 'no-store' });
            if (!res.ok) throw new Error('Request failed (' + res.status + ').');
            var data = await res.json();
            faceDashboardUsers = data.users || [];
            document.getElementById('face-dashboard-updated').textContent =
                new Date().toLocaleTimeString();
            error.hidden = true;
            renderFaceDashboard();
        } catch (err) {
            error.textContent = 'Unable to refresh face dashboard: ' +
                (err.message || 'unknown error');
            error.hidden = false;
        } finally {
            faceDashboardRefreshing = false;
        }
    }

    window.addEventListener('resize', function() {
        updateFaceGridLayout(faceGridRenderedCount);
    });

    // Bell notifications helpers
    function loadNotifStorage() {
        try {
            var raw = localStorage.getItem('doorguard_notifs_v1');
            if (raw) {
                var parsed = JSON.parse(raw);
                if (Array.isArray(parsed.items)) notifications = parsed.items;
                if (parsed.seen && typeof parsed.seen === 'object') seenKeys = parsed.seen;
                initializedSync = !!parsed.initialized;
            }
        } catch (e) {}
    }
    function saveNotifStorage() {
        try {
            localStorage.setItem('doorguard_notifs_v1', JSON.stringify({
                items: notifications.slice(0, 40),
                seen: seenKeys,
                initialized: initializedSync
            }));
        } catch (e) {}
    }
    function renderNotifications() {
        var unreadCount = notifications.filter(function(n) { return !n.read; }).length;
        var badge = document.getElementById('bell-badge');
        badge.textContent = String(unreadCount);
        badge.classList.toggle('hidden', unreadCount === 0);

        var listEl = document.getElementById('bell-list');
        if (!notifications.length) {
            listEl.innerHTML = '<p class="empty">No check-in, check-out, or unknown alerts yet.</p>';
            return;
        }
        listEl.innerHTML = notifications.slice(0, 25).map(function(n, idx) {
            return '<div class="notif-item ' + (n.read ? '' : 'unread') + '" data-notif-idx="' + idx + '">' +
                '<div><strong>' + escapeHtml(n.title) + '</strong></div>' +
                '<div class="notif-meta"><span>' + escapeHtml(n.detail) + '</span><span>' + escapeHtml(n.time) + '</span></div>' +
                '</div>';
        }).join('');
    }
    function pushNotification(key, title, detail, timeStr, target) {
        if (seenKeys[key]) return;
        seenKeys[key] = true;
        notifications.unshift({
            key: key, title: title, detail: detail,
            time: timeStr || '', read: false, target: target || null
        });
        if (notifications.length > 40) notifications = notifications.slice(0, 40);
        saveNotifStorage();
        renderNotifications();
        showToast(title, detail, timeStr, target);
    }
    function showToast(title, detail, timeStr, target) {
        var container = document.getElementById('toast-container');
        if (!container) return;
        var el = document.createElement('div');
        var cls = 'toast';
        if (target && target.type === 'unknowns') cls += ' error';
        else if (detail && detail.indexOf('OUT') !== -1) cls += ' warn';
        el.className = cls;
        el.innerHTML = '<div><strong>' + escapeHtml(title) + '</strong></div>' +
            '<div class="toast-meta">' + escapeHtml(detail || '') + (timeStr ? ' &bull; ' + escapeHtml(timeStr) : '') + '</div>';
        container.appendChild(el);
        requestAnimationFrame(function() { el.classList.add('show'); });
        setTimeout(function() {
            el.classList.remove('show');
            setTimeout(function() { if (el.parentNode) el.parentNode.removeChild(el); }, 250);
        }, 4200);
    }
    function ingestActivity(attList, unkList) {
        if (!initializedSync) {
            (attList || []).forEach(function(r) {
                lastAttStatusByName[r.name] = r.status;
                seenKeys['att:' + r.name + ':' + r.status + ':' + (r.last_checkout || r.last_seen)] = true;
            });
            (unkList || []).forEach(function(u) {
                seenKeys['unk:' + u.detected_at + ':' + u.photo_path] = true;
            });
            initializedSync = true;
            saveNotifStorage();
            return;
        }
        (attList || []).forEach(function(r) {
            var evTime = (r.status === 'OUT' && r.last_checkout) ? r.last_checkout : r.last_seen;
            var prevStatus = lastAttStatusByName[r.name];
            lastAttStatusByName[r.name] = r.status;
            // Only notify on initial check-in or actual status transition (e.g., IN -> OUT or OUT -> IN)
            if (prevStatus === undefined || prevStatus !== r.status) {
                var key = 'att:' + r.name + ':' + r.status + ':' + (r.status === 'OUT' ? (r.last_checkout || evTime) : (r.first_checkin || evTime));
                var label = r.status === 'OUT' ? 'Check-Out' : (r.status === 'IN' ? 'Check-In' : r.status);
                pushNotification(key, r.name + ' — ' + label, 'Status: ' + r.status, evTime, { type: 'user', name: r.name });
            }
        });
        (unkList || []).forEach(function(u) {
            var key = 'unk:' + u.detected_at + ':' + u.photo_path;
            pushNotification(key, 'Unknown Detection', 'Unrecognized face captured', u.detected_at, { type: 'unknowns' });
        });
    }

    async function openUserEvents(name) {
        document.getElementById('events-title').textContent = name + ' — Door Check-In / Check-Out Events';
        document.getElementById('events-body').innerHTML = '<p class="empty">Loading events...</p>';
        document.getElementById('events-modal').classList.add('open');
        try {
            var res = await fetch('/api/timeline/' + encodeURIComponent(name));
            var data = await res.json();
            if (!data.events || data.events.length === 0) {
                document.getElementById('events-body').innerHTML = '<p class="empty">No door events recorded for this user today.</p>';
                return;
            }
            document.getElementById('events-body').innerHTML = data.events.map(function(e) {
                return '<div class="timeline-item"><strong>' + escapeHtml(e.event_type) + '</strong><span style="color:var(--muted)">' + escapeHtml(e.event_time) + '</span></div>';
            }).join('');
        } catch (err) {
            document.getElementById('events-body').innerHTML = '<p class="empty">Could not load events.</p>';
        }
    }
    function closeEventsModal() {
        document.getElementById('events-modal').classList.remove('open');
    }

    // Webcam / live feed capture helpers
    function stopWebcam() {
        if (webcamStream) {
            webcamStream.getTracks().forEach(function(t) { t.stop(); });
            webcamStream = null;
        }
        var vid = document.getElementById('webcam-video');
        vid.style.display = 'none';
        vid.srcObject = null;
    }
    function stopLiveFeed() {
        var img = document.getElementById('feed-live-img');
        img.onload = null;
        img.onerror = null;
        img.removeAttribute('src');
        img.style.display = 'none';
        liveFeedActive = false;
    }
    function setCamStatus(msg) {
        document.getElementById('cam-status').textContent = msg;
    }
    function attachDataUrlToPoseInput(dataUrl, pose) {
        var input = document.getElementById('photo-' + pose);
        if (!input || !dataUrl) return;
        var parts = dataUrl.split(',');
        var mime = (parts[0].match(/:(.*?);/) || [])[1] || 'image/jpeg';
        var bstr = atob(parts[1]);
        var n = bstr.length;
        var u8 = new Uint8Array(n);
        for (var i = 0; i < n; i++) u8[i] = bstr.charCodeAt(i);
        var file = new File([u8], pose + '_capture.jpg', { type: mime });
        var dt = new DataTransfer();
        dt.items.add(file);
        input.files = dt.files;
        var tag = document.getElementById('tag-' + pose);
        if (tag) tag.textContent = 'Captured from camera';
    }

    function openRegisterModal() {
        document.getElementById('register-title').textContent = 'Register User';
        document.getElementById('person-name').value = '';
        document.getElementById('person-name').readOnly = false;
        document.getElementById('source-photo').value = '';
        document.getElementById('edit-slug').value = '';
        document.getElementById('register-submit').textContent = 'Save Registration';
        document.getElementById('existing-photos').innerHTML = '';
        document.getElementById('existing-photos').style.display = 'none';
        document.querySelectorAll('.pose-grid input[type="file"]').forEach(function(input) { input.value = ''; });
        document.getElementById('unknown-preview').style.display = 'none';
        document.querySelectorAll('.pose-tag').forEach(function(t) { t.textContent = ''; });
        stopWebcam();
        stopLiveFeed();
        setCamStatus('Start the laptop webcam or configured live camera feed, then capture a pose.');
        document.getElementById('register-modal').classList.add('open');
    }
    async function openRegisteredUsersModal() {
        document.getElementById('registered-users-modal').classList.add('open');
        await refreshRegisteredUsers();
    }
    function closeRegisteredUsersModal() {
        document.getElementById('registered-users-modal').classList.remove('open');
    }
    async function refreshRegisteredUsers() {
        var body = document.getElementById('registered-users-body');
        body.innerHTML = '<p class="empty">Loading registered users...</p>';
        try {
            var res = await fetch('/api/registered-users', { cache: 'no-store' });
            var data = await res.json();
            if (!res.ok) {
                body.innerHTML = '<p class="empty">' + escapeHtml(data.error || 'Could not load registered users.') + '</p>';
                return;
            }
            if (!data.users || !data.users.length) {
                body.innerHTML = '<p class="empty">No registered users yet.</p>';
                return;
            }
            body.innerHTML = data.users.map(function(user) {
                var poseCards = ['front', 'left', 'right', 'down', 'back', 'up'].map(function(pose) {
                    var photos = user.poses[pose] || [];
                    if (!photos.length) {
                        return '<div class="registered-pose"><strong>' + pose.toUpperCase() + '</strong><div>No photo</div></div>';
                    }
                    return photos.map(function(photo) {
                        return '<div class="registered-pose"><strong>' + pose.toUpperCase() + '</strong><a href="' +
                            escapeHtml(photo.url) + '" target="_blank"><img src="' + escapeHtml(photo.url) +
                            '" alt="' + escapeHtml(user.name) + ' ' + pose + '"></a></div>';
                    }).join('');
                }).join('');
                return '<div class="registered-user-card"><div class="registered-user-head"><strong>' +
                    escapeHtml(user.name) + '</strong><div class="filters"><button type="button" class="btn-secondary btn-sm btn-edit-registered" data-slug="' +
                    escapeHtml(user.slug) + '">Edit Photos</button><button type="button" class="close-x btn-delete-registered" data-slug="' +
                    escapeHtml(user.slug) + '">Delete User</button></div></div><div class="registered-pose-grid">' +
                    poseCards + '</div></div>';
            }).join('');
        } catch (err) {
            body.innerHTML = '<p class="empty">Could not load registered users. Check the dashboard connection and logs.</p>';
        }
    }
    function openEditRegisteredUser(user) {
        closeRegisteredUsersModal();
        openRegisterModal();
        document.getElementById('register-title').textContent = 'Edit Registered User Photos';
        document.getElementById('person-name').value = user.name;
        document.getElementById('person-name').readOnly = true;
        document.getElementById('edit-slug').value = user.slug;
        document.getElementById('register-submit').textContent = 'Save Changes';
        var photos = [];
        ['front', 'left', 'right', 'down', 'back', 'up'].forEach(function(pose) {
            var items = user.poses[pose] || [];
            if (items.length) {
                items.forEach(function(photo) {
                    photos.push('<div class="existing-photo">' + pose.toUpperCase() +
                        '<a href="' + escapeHtml(photo.url) + '" target="_blank"><img src="' +
                        escapeHtml(photo.url) + '" alt="' + escapeHtml(user.name) + ' ' + pose + '"></a></div>');
                });
            } else {
                photos.push('<div class="existing-photo">' + pose.toUpperCase() + '<div>No photo saved</div></div>');
            }
        });
        var currentPhotos = document.getElementById('existing-photos');
        currentPhotos.innerHTML = photos.join('');
        currentPhotos.style.display = 'grid';
        setCamStatus('Choose a new file or capture a pose to replace it. Unchanged photos will be kept.');
    }
    function openRegisterFromUnknown(photoPath) {
        openRegisterModal();
        document.getElementById('register-title').textContent = 'Register User (from Unknown)';
        document.getElementById('source-photo').value = photoPath;
        document.getElementById('unknown-preview-img').src = '/' + photoPath + '?t=' + Date.now();
        document.getElementById('unknown-preview').style.display = 'flex';
    }
    function closeRegisterModal() {
        stopWebcam();
        stopLiveFeed();
        document.getElementById('register-modal').classList.remove('open');
    }

    function getFilteredAttendance() {
        var q = (document.getElementById('search-employee').value || '').trim().toLowerCase();
        var st = (document.getElementById('filter-status').value || '').trim().toUpperCase();
        return latestAttendance.filter(function(r) {
            var matchName = !q || String(r.name || '').toLowerCase().indexOf(q) !== -1;
            var matchStatus = !st || String(r.status || '').toUpperCase() === st;
            return matchName && matchStatus;
        });
    }

    function renderAttendanceTable(force) {
        var list = getFilteredAttendance();
        var totalPages = Math.max(1, Math.ceil(list.length / pageSize));
        if (currentPage > totalPages) currentPage = totalPages;
        var startIdx = (currentPage - 1) * pageSize;
        var pageItems = list.slice(startIdx, startIdx + pageSize);

        var sig = JSON.stringify(pageItems) + '|' + currentCacheBust + '|' + currentPage + '|' + pageSize + '|' + list.length;
        if (force || sig !== lastAttSig) {
            lastAttSig = sig;
            var attEl = document.getElementById('attendance-widget');
            if (!list.length) {
                attEl.innerHTML = '<p class="empty">No matching attendance records.</p>';
            } else {
                var rows = pageItems.map(function(r) {
                    var photoCell = r.photo_path
                        ? '<a href="/' + escapeHtml(r.photo_path) + '?t=' + currentCacheBust + '" target="_blank"><img class="thumb" src="/' + escapeHtml(r.photo_path) + '?t=' + currentCacheBust + '" alt="' + escapeHtml(r.name) + '"></a>'
                        : '—';
                    return '<tr class="clickable-row" data-user="' + escapeHtml(r.name) + '">' +
                        '<td><strong>' + escapeHtml(r.name) + '</strong></td>' +
                        '<td>' + badgeHtml(r.status) + '</td>' +
                        '<td>' + escapeHtml(r.first_checkin) + '</td>' +
                        '<td>' + escapeHtml(r.last_seen) + '</td>' +
                        '<td>' + escapeHtml(r.last_checkout || '—') + '</td>' +
                        '<td>' + photoCell + '</td></tr>';
                }).join('');
                attEl.innerHTML = '<table><thead><tr><th>Employee</th><th>Status</th><th>First Check-In</th><th>Last Seen</th><th>Last Check-Out</th><th>Latest Photo</th></tr></thead><tbody>' + rows + '</tbody></table>';
            }
        }

        var infoEl = document.getElementById('pagination-info');
        if (!list.length) {
            infoEl.textContent = 'Showing 0 records';
        } else {
            infoEl.textContent = 'Showing ' + (startIdx + 1) + '–' + Math.min(startIdx + pageSize, list.length) + ' of ' + list.length;
        }
        document.getElementById('page-label').textContent = currentPage + ' / ' + totalPages;
        document.getElementById('page-prev').disabled = currentPage <= 1;
        document.getElementById('page-next').disabled = currentPage >= totalPages;
    }

    function renderUnknownsTable(unknowns) {
        var sig = JSON.stringify(unknowns) + '|' + currentCacheBust;
        if (sig === lastUnkSig) return;
        lastUnkSig = sig;

        var unkEl = document.getElementById('unknowns-widget');
        if (!unknowns || !unknowns.length) {
            unkEl.innerHTML = '<p class="empty">No unknown faces detected today.</p>';
            return;
        }
        var urows = unknowns.map(function(u) {
            var img = '<a href="/' + escapeHtml(u.photo_path) + '?t=' + currentCacheBust + '" target="_blank"><img class="thumb" src="/' + escapeHtml(u.photo_path) + '?t=' + currentCacheBust + '" alt="Unknown"></a>';
            return '<tr><td><span class="badge b-unk">UNKNOWN</span></td><td>' + escapeHtml(u.detected_at) + '</td><td>' + img + '</td>' +
                '<td><button type="button" class="btn btn-sm btn-reg-unknown" data-photo="' + escapeHtml(u.photo_path) + '">+ Register User</button></td></tr>';
        }).join('');
        unkEl.innerHTML = '<table><thead><tr><th>Alert</th><th>Detected At</th><th>Snapshot</th><th>Action</th></tr></thead><tbody>' + urows + '</tbody></table>';
    }

    function setKpiText(id, val) {
        var el = document.getElementById(id);
        var s = String(val);
        if (el && el.textContent !== s) el.textContent = s;
    }

    // Event bindings
    document.querySelectorAll('.tab-btn').forEach(function(btn) {
        btn.addEventListener('click', function() { switchTab(btn.getAttribute('data-tab')); });
    });
    document.getElementById('btn-register-top').addEventListener('click', openRegisteredUsersModal);
    document.getElementById('close-registered-users').addEventListener('click', closeRegisteredUsersModal);
    document.getElementById('registered-users-modal').addEventListener('click', function(e) {
        if (e.target === this) closeRegisteredUsersModal();
    });
    document.getElementById('btn-add-registered-user').addEventListener('click', function() {
        closeRegisteredUsersModal();
        openRegisterModal();
    });
    document.getElementById('registered-users-body').addEventListener('click', async function(e) {
        var editButton = e.target.closest('.btn-edit-registered');
        if (editButton) {
            try {
                var editRes = await fetch('/api/registered-users', { cache: 'no-store' });
                var editData = await editRes.json();
                var user = (editData.users || []).find(function(item) {
                    return item.slug === editButton.getAttribute('data-slug');
                });
                if (editRes.ok && user) openEditRegisteredUser(user);
                else this.innerHTML = '<p class="empty">Could not find that registered user. Refresh and try again.</p>';
            } catch (err) {
                this.innerHTML = '<p class="empty">Could not load this user for editing.</p>';
            }
            return;
        }
        var deleteButton = e.target.closest('.btn-delete-registered');
        if (!deleteButton) return;
        var slug = deleteButton.getAttribute('data-slug');
        if (!window.confirm('Delete this registered user and all saved face photos? Existing attendance history will remain.')) return;
        deleteButton.disabled = true;
        try {
            var deleteRes = await fetch('/api/registered-users/' + encodeURIComponent(slug), { method: 'DELETE' });
            var deleteData = await deleteRes.json();
            if (!deleteRes.ok) {
                window.alert(deleteData.error || 'Could not delete registered user.');
                deleteButton.disabled = false;
                return;
            }
            await refreshRegisteredUsers();
        } catch (err) {
            window.alert('Could not delete registered user. Check the dashboard connection and logs.');
            deleteButton.disabled = false;
        }
    });
    document.getElementById('btn-register-unknown-tab').addEventListener('click', openRegisterModal);
    document.getElementById('close-events-modal').addEventListener('click', closeEventsModal);
    document.getElementById('close-register-modal').addEventListener('click', closeRegisterModal);
    document.getElementById('cancel-register-modal').addEventListener('click', closeRegisterModal);
    document.getElementById('events-modal').addEventListener('click', function(e) {
        if (e.target === this) closeEventsModal();
    });
    document.getElementById('register-modal').addEventListener('click', function(e) {
        if (e.target === this) closeRegisterModal();
    });

    document.getElementById('bell-btn').addEventListener('click', function(e) {
        e.stopPropagation();
        document.getElementById('bell-popover').classList.toggle('open');
    });
    document.getElementById('bell-mark-read').addEventListener('click', function() {
        notifications.forEach(function(n) { n.read = true; });
        saveNotifStorage();
        renderNotifications();
    });
    document.getElementById('bell-list').addEventListener('click', function(e) {
        var item = e.target.closest('.notif-item');
        if (!item) return;
        var idx = parseInt(item.getAttribute('data-notif-idx'), 10);
        var n = notifications[idx];
        if (!n) return;
        n.read = true;
        saveNotifStorage();
        renderNotifications();
        document.getElementById('bell-popover').classList.remove('open');
        if (n.target && n.target.type === 'user') {
            switchTab('home');
            openUserEvents(n.target.name);
        } else if (n.target && n.target.type === 'unknowns') {
            switchTab('unknowns');
        }
    });
    document.addEventListener('click', function(e) {
        if (!e.target.closest('.bell-wrap')) {
            document.getElementById('bell-popover').classList.remove('open');
        }
        var regBtn = e.target.closest('.btn-reg-unknown');
        if (regBtn) {
            e.stopPropagation();
            openRegisterFromUnknown(regBtn.getAttribute('data-photo') || '');
            return;
        }
        var link = e.target.closest('a');
        if (link) return;
        var row = e.target.closest('tr.clickable-row');
        if (row) {
            openUserEvents(row.getAttribute('data-user') || '');
        }
    });

    document.getElementById('search-employee').addEventListener('input', function() {
        currentPage = 1;
        renderAttendanceTable(true);
    });
    document.getElementById('filter-status').addEventListener('change', function() {
        currentPage = 1;
        renderAttendanceTable(true);
    });
    document.getElementById('page-size').addEventListener('change', function() {
        pageSize = parseInt(this.value, 10) || 10;
        currentPage = 1;
        renderAttendanceTable(true);
    });
    document.getElementById('page-prev').addEventListener('click', function() {
        if (currentPage > 1) { currentPage -= 1; renderAttendanceTable(true); }
    });
    document.getElementById('page-next').addEventListener('click', function() {
        var totalPages = Math.max(1, Math.ceil(getFilteredAttendance().length / pageSize));
        if (currentPage < totalPages) { currentPage += 1; renderAttendanceTable(true); }
    });

    // Camera buttons
    document.getElementById('btn-webcam-start').addEventListener('click', async function() {
        try {
            stopWebcam();
            stopLiveFeed();
            webcamStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
            var vid = document.getElementById('webcam-video');
            vid.srcObject = webcamStream;
            vid.style.display = 'block';
            setCamStatus('Webcam live. Click "Capture into Pose" to save.');
        } catch (err) {
            setCamStatus('Webcam unavailable: ' + (err.message || 'permission denied'));
        }
    });
    document.getElementById('btn-feed-snap').addEventListener('click', function() {
        stopWebcam();
        stopLiveFeed();
        var img = document.getElementById('feed-live-img');
        img.onload = function() {
            liveFeedActive = true;
            setCamStatus('Configured camera is live. Click "Capture into Pose" to save the current frame.');
        };
        img.onerror = function() {
            liveFeedActive = false;
            setCamStatus('Could not display configured camera feed. Check the camera URL and dashboard logs.');
        };
        img.style.display = 'block';
        img.src = '/video_feed?registration=' + Date.now();
        liveFeedActive = true;
        setCamStatus('Connecting to configured live camera...');
    });
    document.getElementById('btn-capture-pose').addEventListener('click', function() {
        var pose = document.getElementById('cam-pose').value || 'front';
        var vid = document.getElementById('webcam-video');
        var canvas = document.getElementById('capture-canvas');
        var liveImg = document.getElementById('feed-live-img');
        if (webcamStream && vid.style.display !== 'none' && vid.videoWidth) {
            canvas.width = vid.videoWidth;
            canvas.height = vid.videoHeight;
            canvas.getContext('2d').drawImage(vid, 0, 0);
            attachDataUrlToPoseInput(canvas.toDataURL('image/jpeg', 0.92), pose);
            setCamStatus('Captured webcam frame into ' + pose.toUpperCase() + '.');
        } else if (liveFeedActive && liveImg.complete && liveImg.naturalWidth) {
            canvas.width = liveImg.naturalWidth;
            canvas.height = liveImg.naturalHeight;
            canvas.getContext('2d').drawImage(liveImg, 0, 0);
            attachDataUrlToPoseInput(canvas.toDataURL('image/jpeg', 0.92), pose);
            setCamStatus('Captured live camera frame into ' + pose.toUpperCase() + '.');
        } else {
            setCamStatus('Start the webcam or live feed and wait for the preview before capturing.');
        }
    });
    document.getElementById('btn-webcam-stop').addEventListener('click', function() {
        stopWebcam();
        stopLiveFeed();
        setCamStatus('Camera stopped.');
    });

    async function refreshWidgets() {
        if (isModalOpen()) return;
        try {
            var res = await fetch('/api/widgets', { cache: 'no-store' });
            if (!res.ok) return;
            var data = await res.json();

            setKpiText('kpi-total', data.kpis.total);
            setKpiText('kpi-inside', data.kpis.inside);
            setKpiText('kpi-out', data.kpis.out);
            setKpiText('kpi-unknowns', data.kpis.unknowns);

            var unkBtn = document.getElementById('unknowns-tab-btn');
            var unkLabel = 'Unknown Detections (' + data.kpis.unknowns + ')';
            if (unkBtn.textContent !== unkLabel) unkBtn.textContent = unkLabel;

            latestAttendance = data.attendance || [];
            ingestActivity(latestAttendance, data.unknowns || []);
            renderAttendanceTable(false);
            renderUnknownsTable(data.unknowns || []);
            if (document.getElementById('tab-faces').classList.contains('active')) {
                await refreshFaceDashboard();
            }
        } catch (err) {}
    }

    function applySyncInterval() {
        if (syncTimer) clearInterval(syncTimer);
        var ms = parseInt(document.getElementById('sync-interval').value, 10) || 5000;
        syncTimer = setInterval(refreshWidgets, ms);
    }

    document.getElementById('sync-interval').addEventListener('change', function() {
        try { localStorage.setItem('doorguard_sync_ms', this.value); } catch (e) {}
        applySyncInterval();
        refreshWidgets();
    });

    // Seed initial attendance from DOM rows
    document.querySelectorAll('#attendance-tbody tr.clickable-row').forEach(function(tr) {
        var tds = tr.querySelectorAll('td');
        if (tds.length >= 5) {
            var img = tds[5].querySelector('img');
            var photoPath = '';
            if (img) {
                var src = img.getAttribute('src') || '';
                photoPath = src.split('?')[0].replace(/^\//, '');
            }
            latestAttendance.push({
                name: tds[0].textContent.trim(),
                status: tds[1].textContent.trim(),
                first_checkin: tds[2].textContent.trim(),
                last_seen: tds[3].textContent.trim(),
                last_checkout: tds[4].textContent.trim() === '—' ? '' : tds[4].textContent.trim(),
                photo_path: photoPath
            });
        }
    });

    loadNotifStorage();
    renderNotifications();
    renderAttendanceTable(true);

    try {
        var saved = localStorage.getItem('doorguard_sync_ms');
        if (saved && ['5000','10000','30000','60000','300000'].indexOf(saved) !== -1) {
            document.getElementById('sync-interval').value = saved;
        }
    } catch (e) {}
    applySyncInterval();
    refreshWidgets();
})();
</script>
</body>
</html>"""


def purge_unknowns_matching_person(person_dir: str, slug: str, source_photo: str = ""):
    """Remove unknown_logs rows (and their snapshot files) matching the registered source photo or face."""
    to_delete_ids = set()
    to_delete_paths = set()

    conn = _open_db_connection()
    cur = conn.cursor()

    # 1. Always remove the exact unknown snapshot the user clicked "+ Register User" on
    if source_photo:
        norm_src = os.path.normpath(source_photo).replace("\\", "/")
        cur.execute("SELECT id, photo_path FROM unknown_logs")
        for uid, ppath in cur.fetchall():
            if ppath and os.path.normpath(ppath).replace("\\", "/") == norm_src:
                to_delete_ids.add(uid)
                to_delete_paths.add(ppath)

    # 2. Face-match purge against ALL saved angles (front/left/right/down/back) of this user
    try:
        import face_recognition
        import numpy as np

        profiles = build_known_encodings(person_dir)
        prof = profiles.get(slug)
        known_encs = (prof.get("encodings") or []) if prof else []

        if known_encs:
            cur.execute("PRAGMA table_info(unknown_logs)")
            cols = [r[1] for r in cur.fetchall()]
            has_blob = "encoding_blob" in cols

            if has_blob:
                cur.execute("SELECT id, photo_path, encoding_blob FROM unknown_logs")
            else:
                cur.execute("SELECT id, photo_path FROM unknown_logs")
            rows = cur.fetchall()

            for row in rows:
                uid = row[0]
                if uid in to_delete_ids:
                    continue
                photo_path = row[1]
                blob = row[2] if has_blob else None

                enc = None
                if blob:
                    arr = np.frombuffer(blob, dtype=np.float64)
                    if arr.size == 128:
                        enc = arr

                if enc is None:
                    full_photo = resolve_capture_path(photo_path)
                    if full_photo:
                        try:
                            img = face_recognition.load_image_file(full_photo)
                            encs = face_recognition.face_encodings(img)
                            if encs:
                                enc = encs[0]
                        except Exception:
                            enc = None

                if enc is not None:
                    dists = face_recognition.face_distance(known_encs, enc)
                    if len(dists) and float(np.min(dists)) <= 0.56:
                        to_delete_ids.add(uid)
                        if photo_path:
                            to_delete_paths.add(photo_path)
    except Exception:
        pass

    if to_delete_ids:
        id_list = list(to_delete_ids)
        placeholders = ",".join("?" for _ in id_list)
        cur.execute(f"DELETE FROM unknown_logs WHERE id IN ({placeholders})", id_list)
        conn.commit()
    conn.close()

    for rel_path in to_delete_paths:
        full_path = resolve_capture_path(rel_path)
        if full_path and os.path.exists(full_path):
            try:
                os.remove(full_path)
            except OSError:
                pass

    return len(to_delete_ids)

def safe_slug(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_ -]", "", name).strip().lower()
    return "_".join(cleaned.split())

def registered_face_files():
    profiles = {}
    if not os.path.isdir(KNOWN_FACES_DIR):
        return profiles
    valid_poses = {"front", "left", "right", "down", "back", "up"}
    for filename in sorted(os.listdir(KNOWN_FACES_DIR)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        full_path = os.path.join(KNOWN_FACES_DIR, filename)
        if not os.path.isfile(full_path):
            continue
        slug, pose = parse_slug_and_pose(filename)
        if pose not in valid_poses:
            continue
        profiles.setdefault(slug, {}).setdefault(pose, []).append(filename)
    return profiles

def face_dashboard_users(today_str: str):
    conn = _open_db_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT name, status FROM attendance WHERE att_date = ?",
        (today_str,),
    )
    statuses = {name: status for name, status in cur.fetchall()}
    cur.execute(
        """
        SELECT name,
               MAX(CASE WHEN event_type = 'CHECK_IN' THEN event_time END),
               MAX(CASE WHEN event_type = 'CHECK_OUT' THEN event_time END)
        FROM door_events
        WHERE att_date = ?
        GROUP BY name
        """,
        (today_str,),
    )
    event_times = {
        name: {"last_checkin": last_checkin, "last_checkout": last_checkout}
        for name, last_checkin, last_checkout in cur.fetchall()
    }
    conn.close()

    users = []
    for slug, poses in sorted(registered_face_files().items()):
        name = display_name_from_slug(slug)
        filenames = poses.get("front") or next(iter(poses.values()))
        filename = filenames[0]
        photo_path = os.path.join(KNOWN_FACES_DIR, filename)
        users.append(
            {
                "slug": slug,
                "name": name,
                "status": statuses.get(name, "NO ACTIVITY"),
                "last_checkin": event_times.get(name, {}).get("last_checkin"),
                "last_checkout": event_times.get(name, {}).get("last_checkout"),
                "photo_url": url_for(
                    "serve_known_face",
                    filename=filename,
                    v=int(os.path.getmtime(photo_path)),
                ),
            }
        )
    return users

@app.route("/known_faces/<path:filename>")
def serve_known_face(filename):
    response = send_from_directory(KNOWN_FACES_DIR, filename)
    response.headers["Cache-Control"] = "no-store, max-age=0"
    return response

@app.route("/api/registered-users")
def api_registered_users():
    users = []
    for slug, poses in sorted(registered_face_files().items()):
        photos = {}
        for pose, filenames in poses.items():
            photos[pose] = [
                {
                    "filename": filename,
                    "url": url_for(
                        "serve_known_face",
                        filename=filename,
                        v=int(os.path.getmtime(os.path.join(KNOWN_FACES_DIR, filename))),
                    ),
                }
                for filename in filenames
            ]
        users.append({"slug": slug, "name": display_name_from_slug(slug), "poses": photos})
    return jsonify({"users": users})

@app.route("/api/face-dashboard")
def api_face_dashboard():
    today_str = date.today().isoformat()
    return jsonify({"date": today_str, "users": face_dashboard_users(today_str)})

@app.route("/api/registered-users/<slug>", methods=["DELETE"])
def delete_registered_user(slug):
    normalized_slug = safe_slug(slug)
    profiles = registered_face_files()
    if not normalized_slug or normalized_slug != slug or normalized_slug not in profiles:
        return jsonify({"error": "Registered user not found."}), 404
    filenames = [filename for pose_files in profiles[normalized_slug].values() for filename in pose_files]
    try:
        for filename in filenames:
            os.remove(os.path.join(KNOWN_FACES_DIR, filename))
    except OSError:
        app.logger.exception("Failed to delete registered face photos for %s", normalized_slug)
        return jsonify({"error": "Could not delete all registered photos. Check dashboard logs and try again."}), 500
    return jsonify({"deleted": normalized_slug, "photos_deleted": len(filenames)})

def resolve_capture_path(photo_path: str):
    if not photo_path:
        return None
    norm = os.path.normpath(photo_path).replace("\\", "/")
    base = os.path.normpath(CAPTURES_DIR).replace("\\", "/")
    if not norm.startswith(base + "/"):
        return None
    full = os.path.abspath(norm)
    root = os.path.abspath(CAPTURES_DIR)
    if not full.startswith(root + os.sep):
        return None
    return full if os.path.exists(full) else None

@app.route("/captures/<path:filename>")
def serve_capture(filename):
    resp = send_from_directory(CAPTURES_DIR, filename)
    resp.headers["Cache-Control"] = "no-store, max-age=0"
    return resp

@app.route("/api/camera/snapshot")
def api_camera_snapshot():
    src = 0 if CAMERA_URL.strip() == "0" else CAMERA_URL
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        cap.release()
        return jsonify({"error": f"Cannot open camera feed ({CAMERA_URL})."}), 503
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return jsonify({"error": "Failed to capture frame from live camera feed."}), 503
    ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok_enc:
        return jsonify({"error": "Failed to encode snapshot."}), 500
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return jsonify({"image": "data:image/jpeg;base64," + b64})

def _draw_door_line(frame):
    preview = frame.copy()
    frame_height, frame_width = preview.shape[:2]
    line_x = int(frame_width * DOOR_LINE_X_RATIO)
    left_label = "CHECK-OUT" if DOOR_ENTRY_SIDE == "left" else "CHECK-IN"
    right_label = "CHECK-IN" if DOOR_ENTRY_SIDE == "left" else "CHECK-OUT"
    label_y = max(22, frame_height - 16)
    for label, region_start, region_end in (
        (left_label, 0, line_x),
        (right_label, line_x, frame_width),
    ):
        color = (74, 222, 128) if label == "CHECK-IN" else (0, 215, 255)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 2.2
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, thickness
        )
        available_width = region_end - region_start - 16
        if available_width <= 0:
            continue
        if text_width > available_width:
            font_scale *= available_width / text_width
            if font_scale < 0.55:
                continue
            (text_width, text_height), baseline = cv2.getTextSize(
                label, font, font_scale, thickness
            )
        region_center = (region_start + region_end) // 2
        text_x = region_center - text_width // 2
        background_top = max(0, label_y - text_height - 8)
        background_bottom = min(frame_height - 1, label_y + baseline + 4)
        cv2.rectangle(
            preview,
            (max(0, text_x - 6), background_top),
            (min(frame_width - 1, text_x + text_width + 6), background_bottom),
            (2, 6, 23),
            -1,
        )
        cv2.putText(
            preview,
            label,
            (text_x, label_y),
            font,
            font_scale,
            color,
            thickness,
        )
    cv2.line(preview, (line_x, 0), (line_x, frame_height - 1), (56, 189, 248), 2)
    cv2.putText(
        preview,
        "DOOR LINE",
        (max(8, line_x - 45), 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (56, 189, 248),
        2,
    )
    return preview


def _mjpeg_generator(show_door_line=False):
    src = 0 if CAMERA_URL.strip() == "0" else CAMERA_URL
    reader = LatestFrameReader(src).start()
    try:
        while True:
            ok, frame = reader.read()
            if not ok or frame is None:
                time.sleep(0.1)
                continue
            if show_door_line:
                frame = _draw_door_line(frame)
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if not ok_enc:
                time.sleep(0.08)
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )
            time.sleep(0.08)
    finally:
        reader.release()

@app.route("/video_feed")
def video_feed():
    return Response(
        _mjpeg_generator(show_door_line=request.args.get("overlay") == "door-line"),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, max-age=0"},
    )

@app.route("/api/widgets")
def api_widgets():
    today_str = date.today().isoformat()
    conn = _open_db_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT name, status, first_checkin, last_seen, last_checkout, photo_path FROM attendance WHERE att_date = ? ORDER BY last_seen DESC, first_checkin DESC",
        (today_str,),
    )
    att_rows = cur.fetchall()
    cur.execute("SELECT detected_at, photo_path FROM unknown_logs WHERE att_date = ? ORDER BY detected_at DESC", (today_str,))
    unk_rows = cur.fetchall()
    conn.close()

    inside_count = sum(1 for r in att_rows if r[1] == "IN")
    out_count = sum(1 for r in att_rows if r[1] == "OUT")

    return jsonify({
        "kpis": {
            "total": len(att_rows),
            "inside": inside_count,
            "out": out_count,
            "unknowns": len(unk_rows),
        },
        "attendance": [
            {
                "name": r[0], "status": r[1], "first_checkin": r[2],
                "last_seen": r[3], "last_checkout": r[4], "photo_path": r[5],
            }
            for r in att_rows
        ],
        "unknowns": [{"detected_at": r[0], "photo_path": r[1]} for r in unk_rows],
        "cache_bust": int(time.time()),
    })

@app.route("/api/timeline/<path:name>")
def api_timeline(name):
    today_str = date.today().isoformat()
    conn = _open_db_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT event_type, event_time FROM door_events WHERE att_date = ? AND name = ? ORDER BY id DESC",
        (today_str, name),
    )
    rows = cur.fetchall()
    conn.close()
    return jsonify({"name": name, "events": [{"event_type": r[0], "event_time": r[1]} for r in rows]})

@app.route("/register", methods=["POST"])
def register_person():
    raw_name = (request.form.get("name") or "").strip()
    slug = safe_slug(raw_name)
    if not slug:
        return redirect(url_for("index", tab="home", msg="Please enter a valid person name.", msg_type="error"))
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    edit_slug = (request.form.get("edit_slug") or "").strip()
    if edit_slug:
        current_profiles = registered_face_files()
        if safe_slug(edit_slug) != edit_slug or edit_slug != slug or edit_slug not in current_profiles:
            return redirect(url_for("index", tab="home", msg="Registered user was not found. Please reopen the user list.", msg_type="error"))
        pose_updates = []
        for pose in ("front", "left", "right", "down", "back"):
            upload = request.files.get(f"photo_{pose}")
            if not upload or not upload.filename:
                continue
            ext = os.path.splitext(upload.filename)[1].lower()
            if ext not in (".jpg", ".jpeg", ".png", ".webp"):
                return redirect(url_for("index", tab="home", msg=f"Unsupported image type for {pose} pose.", msg_type="error"))
            contents = upload.read()
            try:
                image = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR) if contents else None
            except cv2.error:
                image = None
            if image is None:
                return redirect(url_for("index", tab="home", msg=f"Invalid image for {pose} pose.", msg_type="error"))
            pose_updates.append((pose, ext, image))
        if not pose_updates:
            return redirect(url_for("index", tab="home", msg="Choose or capture at least one new pose photo.", msg_type="error"))
        for pose, ext, image in pose_updates:
            filename = f"{edit_slug}_{pose}{ext}"
            if not cv2.imwrite(os.path.join(KNOWN_FACES_DIR, filename), image):
                return redirect(url_for("index", tab="home", msg=f"Could not save the {pose} pose photo.", msg_type="error"))
            for old_filename in current_profiles[edit_slug].get(pose, []):
                if old_filename != filename:
                    try:
                        os.remove(os.path.join(KNOWN_FACES_DIR, old_filename))
                    except OSError:
                        app.logger.exception("Failed to remove replaced registered pose photo %s", old_filename)
                        return redirect(url_for("index", tab="home", msg=f"New {pose} photo saved, but an older copy could not be removed. Check dashboard logs.", msg_type="error"))
        return redirect(url_for("index", tab="home", t=int(time.time())))

    saved_count = 0
    source_photo = (request.form.get("source_photo") or "").strip()
    src_file = resolve_capture_path(source_photo)
    if src_file:
        img = cv2.imread(src_file)
        if img is not None:
            cv2.imwrite(os.path.join(KNOWN_FACES_DIR, f"{slug}_front.jpg"), img)
            saved_count += 1
    for pose in ("front", "left", "right", "down", "back"):
        upload = request.files.get(f"photo_{pose}")
        if upload and upload.filename:
            ext = os.path.splitext(upload.filename)[1].lower()
            if ext not in (".jpg", ".jpeg", ".png"):
                ext = ".jpg"
            upload.save(os.path.join(KNOWN_FACES_DIR, f"{slug}_{pose}{ext}"))
            saved_count += 1
    if saved_count == 0:
        return redirect(url_for("index", tab="home", msg="Please select at least one photo.", msg_type="error"))
    purge_unknowns_matching_person(KNOWN_FACES_DIR, slug, source_photo=source_photo)
    return redirect(url_for("index", tab="home", t=int(time.time())))

@app.route("/export.csv")
def export_csv():
    today_str = date.today().isoformat()
    conn = _open_db_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT name, status, first_checkin, last_seen, last_checkout FROM attendance WHERE att_date = ? ORDER BY last_seen DESC, first_checkin DESC",
        (today_str,),
    )
    rows = cur.fetchall()
    conn.close()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Name", "Status", "First Check-In", "Last Seen", "Last Check-Out"])
    writer.writerows(rows)
    return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": f"attachment; filename=attendance_{today_str}.csv"})

@app.route("/")
def index():
    today_str = date.today().isoformat()
    active_tab = request.args.get("tab", "home")
    if active_tab not in ("home", "unknowns", "faces"):
        active_tab = "home"
    msg = ""
    msg_type = request.args.get("msg_type", "ok")
    conn = _open_db_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT name, status, first_checkin, last_seen, last_checkout, photo_path FROM attendance WHERE att_date = ? ORDER BY last_seen DESC, first_checkin DESC",
        (today_str,),
    )
    attendance = cur.fetchall()
    cur.execute("SELECT detected_at, photo_path FROM unknown_logs WHERE att_date = ? ORDER BY detected_at DESC", (today_str,))
    unknowns = cur.fetchall()
    conn.close()
    face_users = face_dashboard_users(today_str)
    inside_count = sum(1 for r in attendance if r[1] == "IN")
    out_count = sum(1 for r in attendance if r[1] == "OUT")
    return render_template_string(
        TEMPLATE,
        today=today_str,
        attendance=attendance,
        face_users=face_users,
        face_updated_at=time.strftime("%H:%M:%S"),
        unknowns=unknowns,
        inside_count=inside_count,
        out_count=out_count,
        active_tab=active_tab,
        msg=msg,
        msg_type=msg_type,
        cache_bust=int(time.time()),
        camera_url=CAMERA_URL,
        door_entry_side=DOOR_ENTRY_SIDE,
    )

if __name__ == "__main__":
    os.makedirs(CAPTURES_DIR, exist_ok=True)
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    app.run(host=DASHBOARD_HOST, port=DASHBOARD_PORT, debug=True)