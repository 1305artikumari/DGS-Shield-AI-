"""Streamlit interface for the Enterprise DGA Detection Platform."""

from datetime import datetime, timezone
from html import escape
from time import perf_counter

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import MODELS_DIR, RESULTS_DIR
from src.inference import ModelRepository
from src.utils import read_json

st.set_page_config(
    page_title="DGA Shield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --bg: #0B1120;
        --panel: rgba(17, 24, 39, 0.82);
        --border: rgba(102, 145, 255, 0.20);
        --cyan: #38BDF8;
        --blue: #2563EB;
        --violet: #9b5cff;
        --green: #22C55E;
        --warning: #F59E0B;
        --red: #EF4444;
        --muted: #8fa4c7;
    }
    html, body, [class*="css"] {
        font-family: Inter, "Segoe UI", sans-serif;
    }
    .stApp {
        color: #edf4ff;
        background:
            radial-gradient(circle at 78% -10%, rgba(68, 91, 255, .18), transparent 30%),
            radial-gradient(circle at 5% 85%, rgba(0, 210, 255, .10), transparent 26%),
            linear-gradient(145deg, #0B1120 0%, #0a1020 50%, #080e1b 100%);
    }
    [data-testid="stHeader"] {background: rgba(5, 8, 20, .55); backdrop-filter: blur(14px);}
    .block-container {padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1480px;}
    [data-testid="stSidebar"] {
        background:
            linear-gradient(180deg, rgba(13, 22, 43, .98), rgba(6, 11, 24, .99));
        border-right: 1px solid var(--border);
        box-shadow: 18px 0 55px rgba(0, 0, 0, .25);
    }
    [data-testid="stSidebar"] > div:first-child {padding-top: 1.8rem;}
    [data-testid="stSidebar"] h2 {
        background: linear-gradient(90deg, #fff, var(--cyan));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        letter-spacing: -.03em;
    }
    .brand-card {
        padding: 17px 15px; margin: 0 0 18px; border-radius: 15px;
        border: 1px solid rgba(56,189,248,.22);
        background: linear-gradient(135deg, rgba(37,99,235,.16), rgba(17,24,39,.7));
        box-shadow: 0 14px 32px rgba(0,0,0,.18);
    }
    .brand-name {
        color: #F8FAFC; font-weight: 850; font-size: 1.18rem; letter-spacing: -.03em;
    }
    .brand-sub {
        color: #7185a6; font-size: .64rem; letter-spacing: .13em; margin-top: 4px;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        display:flex;align-items:center;gap:10px;
        padding: .72rem .8rem;
        margin: .18rem 0;
        border-radius: 11px;
        border: 1px solid transparent;
        transition: all .2s ease;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {display:none;}
    [data-testid="stSidebar"] [role="radiogroup"] label::before {
        display:flex;align-items:center;justify-content:center;flex:0 0 29px;
        width:29px;height:29px;border-radius:9px;color:#F8FAFC;font-size:.88rem;
        font-weight:900;border:1px solid rgba(255,255,255,.10);
        box-shadow:0 7px 16px rgba(0,0,0,.20);
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-child(1)::before {
        content:"⌂";background:linear-gradient(145deg,#2563EB,#38BDF8);
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-child(2)::before {
        content:"⚗";background:linear-gradient(145deg,#7C3AED,#C084FC);
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-child(3)::before {
        content:"↗";background:linear-gradient(145deg,#059669,#34D399);
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-child(4)::before {
        content:"▣";background:linear-gradient(145deg,#D97706,#FBBF24);
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-child(5)::before {
        content:"▥";background:linear-gradient(145deg,#DB2777,#F472B6);
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-child(6)::before {
        content:"⌁";background:linear-gradient(145deg,#0891B2,#22D3EE);
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-child(7)::before {
        content:"⚙";background:linear-gradient(145deg,#475569,#94A3B8);
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label:nth-child(8)::before {
        content:"i";background:linear-gradient(145deg,#4F46E5,#818CF8);
        font-family:Georgia,serif;font-style:italic;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(67, 104, 255, .10);
        border-color: rgba(81, 136, 255, .22);
        transform: translateX(3px);
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, rgba(59, 100, 246, .28), rgba(0, 213, 255, .08));
        border-color: rgba(66, 167, 255, .38);
        box-shadow: inset 3px 0 0 var(--cyan), 0 8px 24px rgba(0, 90, 255, .12);
    }
    [data-testid="stMetric"] {
        position: relative;
        overflow: hidden;
        background: linear-gradient(145deg, rgba(17, 29, 55, .92), rgba(9, 16, 33, .90));
        border: 1px solid var(--border);
        border-radius: 17px;
        padding: 20px 20px 18px;
        box-shadow: 0 14px 35px rgba(0, 0, 0, .20), inset 0 1px rgba(255,255,255,.035);
        transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
    }
    [data-testid="stMetric"]::before {
        content: "";
        position: absolute; left: 0; top: 0; width: 100%; height: 3px;
        background: linear-gradient(90deg, var(--blue), var(--cyan), var(--violet));
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-4px);
        border-color: rgba(72, 192, 255, .48);
        box-shadow: 0 18px 42px rgba(0, 104, 255, .18);
    }
    [data-testid="stMetricLabel"] {color: var(--muted); letter-spacing: .04em;}
    [data-testid="stMetricValue"] {font-weight: 780; color: #f6f9ff;}
    .hero {
        position: relative;
        overflow: hidden;
        padding: 38px 40px;
        border: 1px solid rgba(78, 141, 255, .30);
        border-radius: 24px;
        background:
            radial-gradient(circle at 85% 25%, rgba(0, 218, 255, .15), transparent 24%),
            radial-gradient(circle at 70% 100%, rgba(126, 77, 255, .18), transparent 30%),
            linear-gradient(120deg, rgba(15, 28, 57, .98), rgba(8, 15, 32, .95));
        box-shadow: 0 24px 70px rgba(0, 0, 0, .28), inset 0 1px rgba(255,255,255,.05);
        margin-bottom: 26px;
        animation: riseIn .55s ease-out;
    }
    .hero::before {
        content: "";
        position: absolute; width: 260px; height: 260px; right: -60px; top: -115px;
        border: 1px solid rgba(53, 217, 255, .25); border-radius: 50%;
        box-shadow: 0 0 80px rgba(53, 217, 255, .10);
    }
    .hero::after {
        content: "";
        position: absolute; width: 105px; height: 105px; right: 76px; top: 29px;
        border: 1px dashed rgba(143, 105, 255, .38); border-radius: 50%;
        animation: rotate 18s linear infinite;
    }
    .hero-badge {
        display: inline-flex; align-items: center; gap: 8px;
        padding: 6px 11px; margin-bottom: 13px; border-radius: 99px;
        border: 1px solid rgba(56, 230, 161, .28);
        background: rgba(25, 155, 112, .10); color: #6af0bb;
        font-size: .72rem; font-weight: 700; letter-spacing: .10em;
    }
    .pulse {
        width: 7px; height: 7px; border-radius: 50%; background: var(--green);
        box-shadow: 0 0 0 0 rgba(56,230,161,.7); animation: pulse 1.8s infinite;
    }
    .hero h1 {
        position: relative; z-index: 2; margin: 0;
        font-size: clamp(2rem, 4vw, 3.15rem); line-height: 1.05; font-weight: 850;
        letter-spacing: -.045em;
        background: linear-gradient(90deg, #fff 5%, #a8dbff 58%, #8b86ff);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .page-mark {
        display:inline-flex;align-items:center;justify-content:center;flex:0 0 54px;
        width:54px;height:54px;margin-right:18px;border-radius:16px;color:#F8FAFC;
        font-size:1.45rem;font-weight:900;-webkit-text-fill-color:initial;
        border:1px solid rgba(255,255,255,.13);
        box-shadow:0 13px 29px rgba(0,0,0,.24),inset 0 1px rgba(255,255,255,.14);
        text-shadow:0 2px 8px rgba(0,0,0,.28);
        transition:transform .24s ease,box-shadow .24s ease;
    }
    .hero:hover .page-mark {
        transform:translateY(-3px) rotate(-2deg);
        box-shadow:0 18px 36px rgba(0,0,0,.30),0 0 25px rgba(56,189,248,.16),
            inset 0 1px rgba(255,255,255,.18);
    }
    .hero h1:has(.page-mark) {
        display:flex;align-items:center;gap:0;background:none;
        -webkit-text-fill-color:initial;
    }
    .hero h1:has(.page-mark) > span:last-child {
        background:linear-gradient(90deg,#F8FAFC 5%,#BAE6FD 55%,#A5B4FC);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
    }
    .page-mark.dashboard {background:linear-gradient(145deg,#1D4ED8,#38BDF8);}
    .page-mark.test {background:linear-gradient(145deg,#6D28D9,#A855F7);}
    .page-mark.production {background:linear-gradient(145deg,#047857,#22C55E);}
    .page-mark.batch {background:linear-gradient(145deg,#C2410C,#F59E0B);}
    .page-mark.comparison {background:linear-gradient(145deg,#BE185D,#F472B6);}
    .page-mark.analytics {background:linear-gradient(145deg,#0369A1,#22D3EE);}
    .page-mark.settings {background:linear-gradient(145deg,#334155,#94A3B8);}
    .page-mark.about {background:linear-gradient(145deg,#4338CA,#818CF8);}
    .hero p {
        position: relative; z-index: 2; color: #a8b9d5;
        margin: 14px 0 0; font-size: 1.02rem; line-height: 1.75;
    }
    .hero p strong {color: #57dcff; font-weight: 650;}
    .hero.dashboard {border-color:rgba(56,189,248,.32);}
    .hero.test {
        border-color:rgba(167,139,250,.36);
        background:
            radial-gradient(circle at 84% 20%, rgba(167,139,250,.20), transparent 25%),
            linear-gradient(120deg, rgba(32,24,67,.96), rgba(9,16,33,.95));
    }
    .hero.production {
        border-color:rgba(34,197,94,.34);
        background:
            radial-gradient(circle at 84% 20%, rgba(34,197,94,.16), transparent 25%),
            linear-gradient(120deg, rgba(10,47,38,.94), rgba(7,17,29,.97));
    }
    .hero.batch {
        border-color:rgba(245,158,11,.32);
        background:
            radial-gradient(circle at 84% 20%, rgba(245,158,11,.16), transparent 25%),
            linear-gradient(120deg, rgba(58,38,12,.93), rgba(9,16,31,.97));
    }
    .hero.comparison {
        border-color:rgba(245,158,11,.33);
        background:
            radial-gradient(circle at 84% 20%, rgba(251,191,36,.18), transparent 25%),
            linear-gradient(120deg, rgba(50,36,13,.94), rgba(17,17,35,.97));
    }
    .hero.analytics {
        border-color:rgba(45,212,191,.34);
        background:
            radial-gradient(circle at 84% 20%, rgba(45,212,191,.17), transparent 25%),
            linear-gradient(120deg, rgba(9,48,54,.94), rgba(8,15,32,.97));
    }
    .hero.settings {
        border-color:rgba(148,163,184,.28);
        background:
            radial-gradient(circle at 84% 20%, rgba(148,163,184,.14), transparent 25%),
            linear-gradient(120deg, rgba(30,41,59,.96), rgba(9,15,28,.97));
    }
    .hero.about {
        border-color:rgba(236,72,153,.28);
        background:
            radial-gradient(circle at 84% 20%, rgba(236,72,153,.14), transparent 25%),
            linear-gradient(120deg, rgba(55,20,48,.93), rgba(9,15,29,.97));
    }
    .section-title {
        display: flex; align-items: center; gap: 11px; margin: 27px 0 13px;
        color: #eef5ff; font-size: 1.18rem; font-weight: 720; letter-spacing: -.02em;
    }
    .section-title::before {
        content: ""; width: 4px; height: 21px; border-radius: 8px;
        background: linear-gradient(var(--cyan), var(--violet));
        box-shadow: 0 0 13px rgba(53,217,255,.55);
    }
    .model-banner {
        display: flex; align-items: center; justify-content: space-between; gap: 20px;
        padding: 18px 21px; margin-top: 15px; border-radius: 16px;
        background: linear-gradient(90deg, rgba(32, 92, 177, .15), rgba(58, 219, 255, .06));
        border: 1px solid rgba(67, 158, 255, .23);
    }
    .model-banner .name {font-size: 1.04rem; font-weight: 750; color: #ddecff;}
    .model-banner .meta {color: var(--muted); font-size: .82rem; margin-top: 3px;}
    .model-banner .score {
        color: #60edbd; font-size: 1.4rem; font-weight: 800; white-space: nowrap;
    }
    .result-safe, .result-danger {
        position: relative; overflow: hidden; margin: 18px 0;
        padding: 27px; border-radius: 18px; font-size: 1.45rem; font-weight: 800;
        box-shadow: 0 18px 45px rgba(0,0,0,.22);
    }
    .result-safe {
        background: linear-gradient(110deg, rgba(9,55,42,.95), rgba(9,30,29,.9));
        border: 1px solid rgba(56,230,161,.5); color: #69f2bd;
    }
    .result-danger {
        background: linear-gradient(110deg, rgba(69,18,34,.95), rgba(37,12,23,.9));
        border: 1px solid rgba(255,85,120,.55); color: #ff7893;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border); border-radius: 15px; overflow: hidden;
        box-shadow: 0 12px 34px rgba(0,0,0,.16);
    }
    .stButton > button, .stDownloadButton > button {
        min-height: 44px; padding: 0 22px; border-radius: 11px;
        border: 1px solid rgba(81, 187, 255, .45);
        background: linear-gradient(100deg, #315bd9, #167dc2 55%, #109bb4);
        color: white; font-weight: 700;
        box-shadow: 0 10px 28px rgba(26, 103, 219, .25);
        transition: all .2s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #70ddff; transform: translateY(-2px);
        box-shadow: 0 14px 34px rgba(31, 148, 229, .38);
    }
    [data-baseweb="input"], [data-baseweb="select"] > div {
        background: rgba(9, 17, 35, .82) !important;
        border-color: rgba(83, 132, 215, .28) !important;
        border-radius: 11px !important;
    }
    [data-baseweb="input"]:focus-within {
        border-color: var(--cyan) !important;
        box-shadow: 0 0 0 3px rgba(53,217,255,.10);
    }
    [data-testid="stFileUploaderDropzone"] {
        background: rgba(11, 22, 43, .70);
        border: 1px dashed rgba(72, 181, 255, .45); border-radius: 16px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px; padding: 5px; border-radius: 12px; background: rgba(10,18,36,.7);
    }
    .stTabs [data-baseweb="tab"] {border-radius: 9px; padding: 8px 17px;}
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, rgba(67,99,230,.35), rgba(22,156,194,.25));
    }
    [data-testid="stPlotlyChart"] {
        border: 1px solid rgba(92, 133, 210, .15); border-radius: 18px;
        overflow: hidden; box-shadow: 0 14px 38px rgba(0,0,0,.16);
    }
    [data-testid="stProgress"] > div > div > div {
        background: linear-gradient(90deg, var(--blue), var(--cyan)) !important;
        box-shadow: 0 0 16px rgba(56,189,248,.45);
    }
    [data-testid="stProgress"] > div > div {
        background: rgba(59,76,106,.26) !important; border-radius: 99px;
    }
    .status-row {display:flex; gap:9px; flex-wrap:wrap; margin: 8px 0 18px;}
    .status-badge {
        display:inline-flex; align-items:center; gap:6px; padding:7px 10px;
        border-radius:99px; font-size:.72rem; font-weight:750;
        border:1px solid rgba(56,189,248,.22); color:#b9ddf5;
        background:rgba(37,99,235,.09);
    }
    .status-badge.success {
        color:#64e99a; border-color:rgba(34,197,94,.28); background:rgba(34,197,94,.08);
    }
    .info-grid {
        display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr));
        gap:14px; margin: 12px 0 22px;
    }
    .info-card {
        padding:19px; border-radius:15px; background:rgba(17,24,39,.72);
        border:1px solid rgba(92,133,210,.18); box-shadow:0 14px 35px rgba(0,0,0,.16);
        transition:all .22s ease;
    }
    .info-card:hover {transform:translateY(-3px); border-color:rgba(56,189,248,.40);}
    .info-card .icon {font-size:1.35rem; margin-bottom:10px;}
    .info-card .title {font-size:.86rem; color:#F8FAFC; font-weight:750;}
    .info-card .copy {font-size:.75rem; color:#8297b8; line-height:1.55; margin-top:5px;}
    .workflow-shell {
        position:relative; overflow:hidden; padding:27px 22px; margin:12px 0 26px;
        border-radius:19px; border:1px solid rgba(56,189,248,.20);
        background:
            radial-gradient(circle at 50% 0,rgba(37,99,235,.10),transparent 38%),
            rgba(9,16,31,.76);
        box-shadow:0 18px 45px rgba(0,0,0,.20);
    }
    .workflow-shell::before {
        content:"";position:absolute;inset:0;opacity:.16;pointer-events:none;
        background-image:linear-gradient(rgba(56,189,248,.12) 1px,transparent 1px),
            linear-gradient(90deg,rgba(56,189,248,.12) 1px,transparent 1px);
        background-size:28px 28px;
    }
    .workflow-track {
        position:relative;display:flex;align-items:stretch;justify-content:center;
        gap:10px;z-index:1;
    }
    .flow-node {
        flex:1;min-width:130px;padding:18px 13px;border-radius:15px;text-align:center;
        background:linear-gradient(155deg,rgba(24,35,57,.96),rgba(12,20,36,.96));
        border:1px solid rgba(99,145,220,.22);
        box-shadow:0 12px 28px rgba(0,0,0,.20);transition:all .22s ease;
    }
    .flow-node:hover {
        transform:translateY(-5px);border-color:rgba(56,189,248,.50);
        box-shadow:0 18px 38px rgba(16,112,190,.18);
    }
    .flow-node .flow-icon {
        display:flex;align-items:center;justify-content:center;width:42px;height:42px;
        margin:0 auto 10px;border-radius:12px;font-size:1.25rem;
        background:rgba(37,99,235,.14);border:1px solid rgba(56,189,248,.18);
    }
    .flow-node .flow-step {
        color:#38BDF8;font-size:.57rem;font-weight:850;letter-spacing:.12em;
        margin-bottom:5px;
    }
    .flow-node .flow-title {color:#F8FAFC;font-size:.77rem;font-weight:800;}
    .flow-node .flow-copy {color:#7185a6;font-size:.62rem;line-height:1.5;margin-top:6px;}
    .flow-node.ml {border-color:rgba(167,139,250,.30);}
    .flow-node.ml .flow-icon {background:rgba(139,92,246,.14);}
    .flow-node.verdict {
        border-color:rgba(34,197,94,.32);
        background:linear-gradient(155deg,rgba(13,52,42,.95),rgba(10,25,30,.96));
    }
    .flow-arrow {
        display:flex;align-items:center;color:#38BDF8;font-size:1.25rem;
        text-shadow:0 0 14px rgba(56,189,248,.55);animation:arrowPulse 1.8s ease-in-out infinite;
    }
    .flow-legend {
        position:relative;z-index:1;display:flex;justify-content:center;gap:9px;
        flex-wrap:wrap;margin-top:19px;padding-top:16px;
        border-top:1px solid rgba(99,145,220,.13);
    }
    @keyframes arrowPulse {
        0%,100% {opacity:.45;transform:translateX(-2px);}
        50% {opacity:1;transform:translateX(2px);}
    }
    .cyber-table {
        width:100%; border-collapse:separate; border-spacing:0;
        overflow:hidden; border-radius:15px; border:1px solid rgba(92,133,210,.18);
        background:rgba(12,19,34,.72); box-shadow:0 14px 35px rgba(0,0,0,.16);
    }
    .cyber-table th {
        padding:13px 15px; text-align:left; color:#8da4c7; font-size:.68rem;
        letter-spacing:.08em; text-transform:uppercase; background:rgba(37,99,235,.10);
        border-bottom:1px solid rgba(92,133,210,.16);
    }
    .cyber-table td {
        padding:13px 15px; color:#cbd7e9; font-size:.78rem;
        border-bottom:1px solid rgba(92,133,210,.09);
    }
    .cyber-table tr:last-child td {border-bottom:0;}
    .cyber-table tbody tr {transition:background .18s ease;}
    .cyber-table tbody tr:hover {background:rgba(56,189,248,.055);}
    .pill-safe,.pill-danger,.pill-invalid {
        padding:4px 8px;border-radius:99px;font-size:.66rem;font-weight:750;
    }
    .pill-safe {color:#5ee595;background:rgba(34,197,94,.11);border:1px solid rgba(34,197,94,.22);}
    .pill-danger {color:#ff7b7b;background:rgba(239,68,68,.11);border:1px solid rgba(239,68,68,.22);}
    .pill-invalid {color:#f7bd55;background:rgba(245,158,11,.11);border:1px solid rgba(245,158,11,.22);}
    .podium {
        display:grid; grid-template-columns:1fr 1.08fr 1fr; gap:15px;
        align-items:end; margin:34px 0 27px;
    }
    .podium-card {
        position:relative; overflow:hidden; padding:25px 21px 21px;
        border-radius:18px; text-align:center;
        background:linear-gradient(155deg,rgba(24,34,54,.96),rgba(11,18,33,.96));
        border:1px solid rgba(148,163,184,.25);
        box-shadow:0 20px 45px rgba(0,0,0,.24);
        transition:transform .25s ease,border-color .25s ease,box-shadow .25s ease;
        animation:riseIn .55s ease-out both;
    }
    .podium-card:hover {transform:translateY(-7px);box-shadow:0 28px 58px rgba(0,0,0,.32);}
    .podium-card::before {
        content:""; position:absolute; left:0; top:0; width:100%; height:3px;
        background:linear-gradient(90deg,transparent,#94A3B8,transparent);
    }
    .podium-card.rank-1 {
        min-height:275px; padding-top:31px; transform:translateY(-15px);
        border-color:rgba(245,158,11,.50);
        background:
            radial-gradient(circle at 50% 0,rgba(245,158,11,.18),transparent 38%),
            linear-gradient(155deg,rgba(49,38,18,.97),rgba(14,20,33,.97));
        box-shadow:0 25px 65px rgba(245,158,11,.12),0 20px 45px rgba(0,0,0,.28);
    }
    .podium-card.rank-1:hover {transform:translateY(-22px);}
    .podium-card.rank-1::before {
        background:linear-gradient(90deg,transparent,#F59E0B,#FCD34D,#F59E0B,transparent);
    }
    .podium-card.rank-2 {border-color:rgba(203,213,225,.34);animation-delay:.08s;}
    .podium-card.rank-3 {border-color:rgba(205,127,50,.38);animation-delay:.16s;}
    .podium-card.rank-3::before {
        background:linear-gradient(90deg,transparent,#CD7F32,transparent);
    }
    .podium-medal {font-size:2.35rem;filter:drop-shadow(0 8px 15px rgba(0,0,0,.3));}
    .podium-rank {
        color:#7185a6;font-size:.64rem;font-weight:800;letter-spacing:.15em;
        margin-top:8px;text-transform:uppercase;
    }
    .podium-name {
        color:#F8FAFC;font-size:1.08rem;font-weight:820;margin:7px 0 17px;
        letter-spacing:-.02em;
    }
    .podium-score {font-size:2rem;font-weight:880;color:#E8F3FF;line-height:1;}
    .rank-1 .podium-score {color:#FCD34D;text-shadow:0 0 25px rgba(245,158,11,.25);}
    .podium-score-label {font-size:.66rem;color:#7185a6;margin:5px 0 16px;letter-spacing:.08em;}
    .podium-stats {
        display:grid;grid-template-columns:repeat(3,1fr);gap:7px;padding-top:14px;
        border-top:1px solid rgba(148,163,184,.13);
    }
    .podium-stat strong {display:block;color:#DCE7F7;font-size:.78rem;}
    .podium-stat span {display:block;color:#667b9c;font-size:.59rem;margin-top:3px;text-transform:uppercase;}
    .winner-badge {
        position:absolute;right:12px;top:12px;padding:4px 8px;border-radius:99px;
        color:#FCD34D;background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.28);
        font-size:.58rem;font-weight:850;letter-spacing:.07em;
    }
    .footer {
        margin-top: 45px; padding: 22px 5px 6px;
        border-top: 1px solid rgba(105,137,194,.16);
        color: #7185a6; text-align:center; font-size:.76rem;
    }
    .footer strong {color:#b8c8e1;}
    .footer .stack {margin-top:8px; word-spacing:13px; color:#8da4c7;}
    @keyframes riseIn {
        from {opacity: 0; transform: translateY(10px);}
        to {opacity: 1; transform: translateY(0);}
    }
    @keyframes rotate {to {transform: rotate(360deg);}}
    @keyframes pulse {
        0% {box-shadow: 0 0 0 0 rgba(56,230,161,.55);}
        70% {box-shadow: 0 0 0 8px rgba(56,230,161,0);}
        100% {box-shadow: 0 0 0 0 rgba(56,230,161,0);}
    }
    @media (max-width: 800px) {
        .hero {padding: 28px 23px;}
        .hero::after {display:none;}
        .model-banner {align-items: flex-start; flex-direction: column;}
        .podium {grid-template-columns:1fr;align-items:stretch;}
        .podium-card.rank-1 {transform:none;order:-1;min-height:auto;}
        .podium-card.rank-1:hover {transform:translateY(-7px);}
        .workflow-track {flex-direction:column;}
        .flow-arrow {justify-content:center;transform:rotate(90deg);min-height:24px;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def hero(
    title: str,
    subtitle: str,
    variant: str = "dashboard",
    eyebrow: str = "SYSTEM ONLINE",
) -> None:
    st.markdown(
        f'<div class="hero {variant}">'
        f'<div class="hero-badge"><span class="pulse"></span> {eyebrow}</div>'
        f"<h1>{title}</h1><p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )


def section_title(title: str) -> None:
    """Render a consistent dashboard section heading."""

    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def get_repository() -> ModelRepository:
    return ModelRepository()


@st.cache_data
def load_comparison() -> pd.DataFrame:
    path = RESULTS_DIR / "model_comparison.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_test_predictions() -> pd.DataFrame:
    path = RESULTS_DIR / "test_predictions.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def initialize_state() -> None:
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []
    if "detection_threshold" not in st.session_state:
        st.session_state.detection_threshold = 0.5
    if "batch_size" not in st.session_state:
        st.session_state.batch_size = 1000


def run_prediction(
    repository: ModelRepository, domains: object, name: str | None = None
) -> tuple[pd.DataFrame, float]:
    """Run timed inference and apply the dashboard's active threshold."""

    started = perf_counter()
    results = repository.predict(domains, name)
    elapsed_ms = (perf_counter() - started) * 1000
    threshold = float(st.session_state.detection_threshold)
    valid = results["dga_probability"].notna()
    results.loc[valid, "prediction"] = results.loc[valid, "dga_probability"].map(
        lambda probability: "DGA" if probability >= threshold else "Legitimate"
    )
    results.loc[valid, "confidence"] = results.loc[valid, "dga_probability"].map(
        lambda probability: probability
        if probability >= threshold
        else 1 - probability
    )
    per_domain_ms = elapsed_ms / max(len(results), 1)
    return results, per_domain_ms


def record_predictions(
    results: pd.DataFrame, environment: str, prediction_ms: float
) -> None:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    for row in results.head(100).to_dict("records"):
        st.session_state.prediction_history.insert(
            0,
            {
                "time": timestamp,
                "domain": row["domain"],
                "prediction": row["prediction"],
                "confidence": row["confidence"],
                "dga_probability": row.get("dga_probability"),
                "model": row["model"],
                "environment": environment,
                "latency_ms": prediction_ms,
            },
        )
    st.session_state.prediction_history = st.session_state.prediction_history[:100]


def display_prediction(result: pd.Series) -> None:
    if result["prediction"] == "Invalid":
        st.error("Invalid domain. Enter a hostname such as `example.com`.")
        return
    css_class = "result-danger" if result["prediction"] == "DGA" else "result-safe"
    icon = "⚠️" if result["prediction"] == "DGA" else "✅"
    st.markdown(
        f'<div class="{css_class}">{icon} {result["prediction"]}</div>',
        unsafe_allow_html=True,
    )
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(result["dga_probability"]) * 100,
            number={"suffix": "%", "font": {"size": 34, "color": "#F8FAFC"}},
            title={"text": "DGA Threat Probability", "font": {"color": "#8fa4c7"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#617294"},
                "bar": {"color": "#EF4444" if result["dga_probability"] >= 0.5 else "#22C55E"},
                "bgcolor": "rgba(17,24,39,.75)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 35], "color": "rgba(34,197,94,.18)"},
                    {"range": [35, 65], "color": "rgba(245,158,11,.18)"},
                    {"range": [65, 100], "color": "rgba(239,68,68,.20)"},
                ],
                "threshold": {
                    "line": {"color": "#F8FAFC", "width": 3},
                    "thickness": 0.75,
                    "value": float(st.session_state.detection_threshold) * 100,
                },
            },
        )
    )
    gauge.update_layout(
        height=270,
        margin={"l": 30, "r": 30, "t": 55, "b": 15},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#F8FAFC"},
    )
    left, right = st.columns([1, 1.2])
    left.plotly_chart(gauge, width="stretch")
    with right:
        section_title("Prediction Confidence")
        st.progress(float(result["confidence"]), text=f"{result['confidence']:.2%} confident")
        safe, threat = st.columns(2)
        safe.metric("Legitimate", f"{result['legitimate_probability']:.2%}")
        threat.metric("DGA", f"{result['dga_probability']:.2%}")
        threat_level = (
            "CRITICAL"
            if result["dga_probability"] >= 0.8
            else "HIGH"
            if result["dga_probability"] >= 0.6
            else "MEDIUM"
            if result["dga_probability"] >= 0.35
            else "LOW"
        )
        st.markdown(
            '<div class="status-row">'
            f'<span class="status-badge">Threat Level: {threat_level}</span>'
            f'<span class="status-badge success">Model: {result["model"]}</span>'
            "</div>",
            unsafe_allow_html=True,
        )


def footer() -> None:
    st.markdown(
        '<div class="footer"><strong>DGA Shield AI</strong> · Enterprise Domain Security'
        '<div class="stack">Python  TensorFlow  Streamlit  Scikit-learn  Plotly</div></div>',
        unsafe_allow_html=True,
    )


def render_history_table(records: list[dict]) -> None:
    """Render recent scans as a branded, injection-safe security table."""

    rows = []
    for record in records[:10]:
        prediction = str(record.get("prediction", "Invalid"))
        pill_class = {
            "Legitimate": "pill-safe",
            "DGA": "pill-danger",
        }.get(prediction, "pill-invalid")
        confidence = record.get("confidence")
        confidence_text = f"{confidence:.2%}" if pd.notna(confidence) else "—"
        rows.append(
            "<tr>"
            f"<td>{escape(str(record.get('time', '—')))}</td>"
            f"<td><strong>{escape(str(record.get('domain', '—')))}</strong></td>"
            f'<td><span class="{pill_class}">{escape(prediction)}</span></td>'
            f"<td>{confidence_text}</td>"
            f"<td>{escape(str(record.get('model', '—')))}</td>"
            f"<td>{float(record.get('latency_ms', 0)):.1f} ms</td>"
            "</tr>"
        )
    st.markdown(
        '<div style="overflow-x:auto"><table class="cyber-table">'
        "<thead><tr><th>Time</th><th>Domain</th><th>Verdict</th>"
        "<th>Confidence</th><th>Detection Engine</th><th>Latency</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def dashboard_page(repository: ModelRepository) -> None:
    hero(
        '<span class="page-mark dashboard">⬟</span><span>DGA Shield AI</span>',
        "Enterprise Domain Generation Algorithm Detection Platform"
        "<br><strong>Powered by Machine Learning &amp; Deep Learning</strong>",
    )
    stats = read_json(RESULTS_DIR / "dataset_stats.json", {})
    best = repository.registry["models"][repository.best_model_name]
    latencies = [
        item["latency_ms"]
        for item in st.session_state.prediction_history
        if "latency_ms" in item
    ]
    average_latency = sum(latencies) / len(latencies) if latencies else 0
    columns = st.columns(6)
    columns[0].metric("Total Domains", f"{stats.get('total', 0):,}", "Analyzed")
    columns[1].metric("Safe Domains", f"{stats.get('legitimate', 0):,}", "Legitimate")
    columns[2].metric("Malicious Domains", f"{stats.get('dga', 0):,}", "DGA")
    columns[3].metric("Detection Accuracy", f"{best['metrics']['accuracy']:.2%}", "Validated")
    columns[4].metric("Best Model", best["display_name"], "Production")
    columns[5].metric("Avg Prediction", f"{average_latency:.1f} ms", "This session")

    st.markdown(
        '<div class="model-banner">'
        "<div>"
        '<div class="name">⚡ Production engine is active</div>'
        f'<div class="meta">{best["display_name"]} · Best validation ROC-AUC · '
        f'{len(repository.model_names)} models evaluated</div>'
        "</div>"
        f'<div class="score">{best["validation_roc_auc"]:.2%} AUC</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    section_title("Cybersecurity Visualization Center")
    visualization_tabs = st.tabs(
        ["📊 Dataset", "🤖 Training", "📈 Evaluation", "🛡 Prediction"]
    )
    predictions = load_test_predictions()
    comparison = load_comparison()

    chart_data = pd.DataFrame(
        {
            "Class": ["Legitimate", "DGA"],
            "Count": [stats.get("legitimate", 0), stats.get("dga", 0)],
        }
    )
    distribution = px.pie(
        chart_data,
        names="Class",
        values="Count",
        color="Class",
        color_discrete_map={"Legitimate": "#19b785", "DGA": "#ee526d"},
        hole=0.69,
        template="plotly_dark",
    )
    distribution.update_traces(
        textinfo="label+percent",
        textfont={"size": 14},
        marker={"line": {"color": "#0a1020", "width": 4}},
        hovertemplate="<b>%{label}</b><br>%{value:,} domains<br>%{percent}<extra></extra>",
    )
    distribution.update_layout(
        title="Dataset Class Balance",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "y": -0.08},
        margin={"l": 20, "r": 20, "t": 60, "b": 40},
    )

    with visualization_tabs[0]:
        first, second, third = st.columns(3)
        first.plotly_chart(distribution, width="stretch")
        if not predictions.empty and {"domain", "actual"}.issubset(predictions.columns):
            dataset_features = predictions[["domain", "actual"]].copy()
            dataset_features["Domain Length"] = (
                dataset_features["domain"]
                .astype(str)
                .str.replace(".", "", regex=False)
                .str.len()
            )
            dataset_features["Class"] = dataset_features["actual"].map(
                {0: "Legitimate", 1: "DGA"}
            )
            length_histogram = px.histogram(
                dataset_features,
                x="Domain Length",
                color="Class",
                nbins=45,
                barmode="overlay",
                opacity=0.72,
                title="Domain Length Histogram",
                color_discrete_map={"Legitimate": "#22C55E", "DGA": "#EF4444"},
                template="plotly_dark",
            )
            length_histogram.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(8,14,29,.35)",
                yaxis_title="Domains",
                margin={"l": 20, "r": 20, "t": 60, "b": 40},
            )
            second.plotly_chart(length_histogram, width="stretch")

            dataset_features["TLD"] = dataset_features["domain"].astype(str).map(
                lambda domain: f".{domain.rsplit('.', 1)[-1]}"
                if "." in domain
                else "No TLD"
            )
            tld_counts = (
                dataset_features["TLD"].value_counts().head(10).rename_axis("TLD").reset_index(name="Domains")
            )
            top_tld = px.bar(
                tld_counts.sort_values("Domains"),
                x="Domains",
                y="TLD",
                orientation="h",
                title="Top TLD Distribution",
                color="Domains",
                color_continuous_scale=["#1E3A8A", "#2563EB", "#38BDF8"],
                template="plotly_dark",
            )
            top_tld.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(8,14,29,.35)",
                coloraxis_showscale=False,
                margin={"l": 20, "r": 20, "t": 60, "b": 40},
            )
            third.plotly_chart(top_tld, width="stretch")
        else:
            second.info("Domain length data is unavailable.")
            third.info("TLD data is unavailable.")

    with visualization_tabs[1]:
        history = read_json(
            RESULTS_DIR / f"{repository.best_model_name}_history.json", {}
        )
        if history:
            epochs = list(range(1, len(history.get("loss", [])) + 1))
            accuracy_data = pd.DataFrame(
                {
                    "Epoch": epochs,
                    "Training": history.get("accuracy", []),
                    "Validation": history.get("val_accuracy", []),
                }
            ).melt("Epoch", var_name="Series", value_name="Accuracy")
            loss_data = pd.DataFrame(
                {
                    "Epoch": epochs,
                    "Training": history.get("loss", []),
                    "Validation": history.get("val_loss", []),
                }
            ).melt("Epoch", var_name="Series", value_name="Loss")
            accuracy_curve = px.line(
                accuracy_data,
                x="Epoch",
                y="Accuracy",
                color="Series",
                markers=True,
                title=f"{best['display_name']} · Accuracy vs Epoch",
                color_discrete_map={"Training": "#38BDF8", "Validation": "#22C55E"},
                template="plotly_dark",
            )
            loss_curve = px.line(
                loss_data,
                x="Epoch",
                y="Loss",
                color="Series",
                markers=True,
                title=f"{best['display_name']} · Loss vs Epoch",
                color_discrete_map={"Training": "#F59E0B", "Validation": "#EF4444"},
                template="plotly_dark",
            )
            for figure in (accuracy_curve, loss_curve):
                figure.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(8,14,29,.35)",
                )
            train_left, train_right = st.columns(2)
            train_left.plotly_chart(accuracy_curve, width="stretch")
            train_right.plotly_chart(loss_curve, width="stretch")
        else:
            st.info("Training curves are available when the production model is a deep-learning model.")

    with visualization_tabs[2]:
        evaluation = best["metrics"]
        matrix = evaluation["confusion_matrix"]
        confusion_figure = px.imshow(
            matrix,
            text_auto=True,
            x=["Legitimate", "DGA"],
            y=["Legitimate", "DGA"],
            labels={"x": "Predicted", "y": "Actual", "color": "Domains"},
            color_continuous_scale=["#0F172A", "#2563EB", "#38BDF8"],
            title=f"{best['display_name']} · Confusion Matrix",
            template="plotly_dark",
        )
        roc_data = evaluation["roc_curve"]
        roc_figure = go.Figure()
        roc_figure.add_trace(
            go.Scatter(
                x=roc_data["false_positive_rate"],
                y=roc_data["true_positive_rate"],
                mode="lines",
                fill="tozeroy",
                line={"color": "#38BDF8", "width": 3},
                fillcolor="rgba(56,189,248,.10)",
                name=f"ROC-AUC {evaluation['roc_auc']:.4f}",
            )
        )
        roc_figure.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                line={"dash": "dash", "color": "#64748B"},
                name="Random",
            )
        )
        roc_figure.update_layout(
            title="ROC Curve",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(8,14,29,.35)",
        )
        pr_data = evaluation["precision_recall_curve"]
        precision_recall = px.area(
            x=pr_data["recall"],
            y=pr_data["precision"],
            labels={"x": "Recall", "y": "Precision"},
            title="Precision-Recall Curve",
            template="plotly_dark",
        )
        precision_recall.update_traces(line={"color": "#A78BFA", "width": 3})
        precision_recall.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(8,14,29,.35)",
        )
        eval_left, eval_right = st.columns(2)
        eval_left.plotly_chart(confusion_figure, width="stretch")
        eval_right.plotly_chart(roc_figure, width="stretch")
        eval_bottom_left, eval_bottom_right = st.columns(2)
        eval_bottom_left.plotly_chart(precision_recall, width="stretch")
        if not comparison.empty:
            model_chart = px.bar(
                comparison.sort_values("roc_auc"),
                x="roc_auc",
                y="model",
                orientation="h",
                color="roc_auc",
                text=comparison.sort_values("roc_auc")["roc_auc"].map(
                    lambda value: f"{value:.3f}"
                ),
                title="Model Comparison · ROC-AUC",
                color_continuous_scale=["#1E3A8A", "#2563EB", "#38BDF8"],
                template="plotly_dark",
            )
            model_chart.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(8,14,29,.35)",
                coloraxis_showscale=False,
            )
            eval_bottom_right.plotly_chart(model_chart, width="stretch")

    with visualization_tabs[3]:
        latest = (
            st.session_state.prediction_history[0]
            if st.session_state.prediction_history
            else {}
        )
        confidence_value = float(latest.get("confidence", 0) or 0) * 100
        confidence_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=confidence_value,
                number={"suffix": "%", "font": {"color": "#F8FAFC", "size": 35}},
                title={"text": "Latest Prediction Confidence"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#38BDF8"},
                    "bgcolor": "rgba(17,24,39,.8)",
                    "steps": [
                        {"range": [0, 50], "color": "rgba(239,68,68,.16)"},
                        {"range": [50, 80], "color": "rgba(245,158,11,.16)"},
                        {"range": [80, 100], "color": "rgba(34,197,94,.18)"},
                    ],
                },
            )
        )
        confidence_gauge.update_layout(
            height=330,
            paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "#F8FAFC"},
        )
        if st.session_state.prediction_history:
            threat_counts = (
                pd.DataFrame(st.session_state.prediction_history)["prediction"]
                .value_counts()
                .rename_axis("Verdict")
                .reset_index(name="Predictions")
            )
        else:
            probability_column = f"{repository.best_model_name}_probability"
            if not predictions.empty and probability_column in predictions:
                threat_counts = (
                    predictions[probability_column]
                    .ge(st.session_state.detection_threshold)
                    .map({True: "DGA", False: "Legitimate"})
                    .value_counts()
                    .rename_axis("Verdict")
                    .reset_index(name="Predictions")
                )
            else:
                threat_counts = pd.DataFrame(
                    {"Verdict": ["Legitimate", "DGA"], "Predictions": [0, 0]}
                )
        threat_pie = px.pie(
            threat_counts,
            names="Verdict",
            values="Predictions",
            hole=0.65,
            title="Threat Distribution",
            color="Verdict",
            color_discrete_map={
                "Legitimate": "#22C55E",
                "DGA": "#EF4444",
                "Invalid": "#F59E0B",
            },
            template="plotly_dark",
        )
        threat_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        prediction_left, prediction_right = st.columns(2)
        prediction_left.plotly_chart(confidence_gauge, width="stretch")
        prediction_right.plotly_chart(threat_pie, width="stretch")

        if st.session_state.prediction_history:
            timeline = pd.DataFrame(st.session_state.prediction_history)
            timeline["time"] = pd.to_datetime(timeline["time"])
            timeline = (
                timeline.groupby([pd.Grouper(key="time", freq="1min"), "prediction"])
                .size()
                .reset_index(name="Predictions")
            )
            activity = px.area(
                timeline,
                x="time",
                y="Predictions",
                color="prediction",
                title="Prediction Activity Timeline",
                color_discrete_map={
                    "Legitimate": "#22C55E",
                    "DGA": "#EF4444",
                    "Invalid": "#F59E0B",
                },
                template="plotly_dark",
            )
            activity.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(8,14,29,.35)",
                xaxis_title="",
                yaxis_title="Predictions",
            )
            st.plotly_chart(activity, width="stretch")

    section_title("Recent Security Scans")
    if st.session_state.prediction_history:
        render_history_table(st.session_state.prediction_history)
    else:
        st.info("No scans in this session yet. Open Test or Production Environment to analyze a domain.")


def test_page(repository: ModelRepository) -> None:
    hero(
        '<span class="page-mark test">⚗</span><span>Test Environment</span>',
        "Compare any trained detector against an individual domain",
        "test",
        "AI MODEL LAB",
    )
    section_title("Configure Detection Model")
    st.info(
        "🧠 **Recommended for Accuracy & Complex Sequence Analysis**: "
        "Select **Bidirectional LSTM** or **LSTM** for the highest precision and character-level depth."
    )
    labels = {
        name: repository.registry["models"][name]["display_name"]
        for name in repository.model_names
    }
    selected = st.selectbox(
        "Model",
        repository.model_names,
        format_func=lambda name: labels[name],
    )
    selected_metadata = repository.registry["models"][selected]
    st.markdown(
        '<div class="info-grid">'
        '<div class="info-card"><div class="icon">🧠</div>'
        f'<div class="title">{escape(labels[selected])}</div>'
        f'<div class="copy">Architecture: {selected_metadata["type"].replace("_", " ").title()}</div></div>'
        '<div class="info-card"><div class="icon">🎯</div>'
        f'<div class="title">{selected_metadata["metrics"]["accuracy"]:.2%} Accuracy</div>'
        '<div class="copy">Measured on the isolated test partition</div></div>'
        '<div class="info-card"><div class="icon">📡</div>'
        f'<div class="title">{selected_metadata["metrics"]["roc_auc"]:.3f} ROC-AUC</div>'
        '<div class="copy">Discrimination quality across all thresholds</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    section_title("Interactive Domain Scanner")
    domain = st.text_input("Domain", placeholder="example-domain.com", key="test_domain")
    if st.button("Analyze domain", type="primary", key="test_button"):
        if not domain.strip():
            st.warning("Enter a domain to analyze.")
        else:
            with st.status("Initializing AI detection engine...", expanded=True) as status:
                st.write(f"Loading **{labels[selected]}**")
                st.write("Extracting lexical and character-level signals")
                result, latency = run_prediction(repository, [domain], selected)
                status.update(
                    label=f"Analysis completed in {latency:.1f} ms",
                    state="complete",
                    expanded=False,
                )
            record_predictions(result, "Test", latency)
            display_prediction(result.iloc[0])


def production_page(repository: ModelRepository) -> None:
    metadata = repository.registry["models"][repository.best_model_name]
    artifact_path = MODELS_DIR / metadata["artifact"]
    last_updated = (
        datetime.fromtimestamp(artifact_path.stat().st_mtime).strftime("%d %b %Y · %H:%M")
        if artifact_path.exists()
        else "Unavailable"
    )
    hero(
        '<span class="page-mark production">↗</span><span>Production Environment</span>',
        f"Protected by the validated production model: {metadata['display_name']}",
        "production",
        "LIVE PROTECTION",
    )
    st.markdown(
        '<div class="model-banner"><div>'
        '<div class="name">🔒 Production-grade protection enabled</div>'
        f'<div class="meta">Active model: {metadata["display_name"]} · '
        f'Threshold: {st.session_state.detection_threshold:.0%} · Local secure inference</div></div>'
        f'<div class="score">{metadata["metrics"]["accuracy"]:.2%}</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="status-row">'
        '<span class="status-badge success">● Production Online</span>'
        '<span class="status-badge">Model Version: 1.0.0</span>'
        f'<span class="status-badge">Last Updated: {last_updated}</span>'
        '<span class="status-badge">Inference: Local</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    section_title("Domain Security Scan")
    domain = st.text_input("Domain", placeholder="suspicious-domain.net", key="prod_domain")
    if st.button("Run production scan", type="primary", key="prod_button"):
        if not domain.strip():
            st.warning("Enter a domain to analyze.")
        else:
            with st.status("Running production security scan...", expanded=True) as status:
                st.write("Validating domain structure")
                st.write(f"Executing **{metadata['display_name']}**")
                result, latency = run_prediction(repository, [domain])
                status.update(
                    label=f"Security scan completed in {latency:.1f} ms",
                    state="complete",
                    expanded=False,
                )
            record_predictions(result, "Production", latency)
            display_prediction(result.iloc[0])


def batch_page(repository: ModelRepository) -> None:
    hero(
        '<span class="page-mark batch">▣</span><span>Batch Detection</span>',
        "Scan a CSV of domains with the production model",
        "batch",
        "BULK THREAT SCANNER",
    )
    section_title("Upload Domain Intelligence File")
    st.success(
        "⚡ **Recommended for Real-Time Enterprise CSV Scanning**: "
        "Use **XGBoost** or **GRU** for ultra-fast bulk detection with zero false alarms."
    )
    labels = {
        name: repository.registry["models"][name]["display_name"]
        for name in repository.model_names
    }
    batch_model_options = repository.model_names
    default_batch_idx = (
        batch_model_options.index("xgboost")
        if "xgboost" in batch_model_options
        else 0
    )
    selected_batch_model = st.selectbox(
        "Batch Detection Engine",
        batch_model_options,
        index=default_batch_idx,
        format_func=lambda name: f"{labels[name]} {'(Recommended for Bulk CSV)' if name in ('xgboost', 'gru') else ''}",
        key="batch_model_choice",
    )
    upload = st.file_uploader("Upload CSV", type=["csv"])
    if upload is None:
        st.info("The file must include a `domain`, `url`, `hostname`, or `host` column.")
        return
    try:
        frame = pd.read_csv(upload)
        normalized = {str(column).strip().lower(): column for column in frame.columns}
        domain_column = next(
            (normalized[key] for key in ("domain", "url", "hostname", "host") if key in normalized),
            None,
        )
        if domain_column is None:
            st.error("No domain column was found in the uploaded file.")
            return
        if frame.empty:
            st.warning("The uploaded CSV does not contain any rows.")
            return
        st.caption(f"{len(frame):,} rows loaded")
        if st.button("Scan all domains", type="primary"):
            domains = frame[domain_column].fillna("").astype(str)
            batch_size = int(st.session_state.batch_size)
            progress = st.progress(0, text="Preparing batch detection engine...")
            chunks: list[pd.DataFrame] = []
            weighted_latency = 0.0
            for start in range(0, len(domains), batch_size):
                stop = min(start + batch_size, len(domains))
                chunk, chunk_latency = run_prediction(
                    repository, domains.iloc[start:stop], selected_batch_model
                )
                chunks.append(chunk)
                weighted_latency += chunk_latency * len(chunk)
                progress.progress(
                    stop / max(len(domains), 1),
                    text=f"Analyzing domains · {stop:,} / {len(domains):,}",
                )
            results = pd.concat(chunks, ignore_index=True)
            average_latency = weighted_latency / max(len(results), 1)
            progress.progress(1.0, text="Batch detection complete")
            record_predictions(results, "Batch", average_latency)
            output = frame.copy()
            for column in results.columns[1:]:
                output[column] = results[column].to_numpy()
            st.success(f"Scanned {len(output):,} domains.")
            preview = output.head(500)
            styled_preview = preview.style.apply(
                lambda row: [
                    "background-color: rgba(239,68,68,.12); color: #FCA5A5"
                    if row.get("prediction") == "DGA"
                    else "background-color: rgba(34,197,94,.08); color: #86EFAC"
                    if row.get("prediction") == "Legitimate"
                    else "background-color: rgba(245,158,11,.10); color: #FCD34D"
                    for _ in row
                ],
                axis=1,
            ).format(
                {
                    "confidence": "{:.2%}",
                    "dga_probability": "{:.2%}",
                    "legitimate_probability": "{:.2%}",
                },
                na_rep="—",
            )
            st.dataframe(styled_preview, hide_index=True, width="stretch")
            if len(output) > len(preview):
                st.caption(
                    f"Showing the first {len(preview):,} rows. Download includes all "
                    f"{len(output):,} predictions."
                )
            st.download_button(
                "Download results",
                output.to_csv(index=False).encode("utf-8"),
                "dga_predictions.csv",
                "text/csv",
            )
    except Exception as exc:
        st.error(f"Could not process the CSV: {exc}")


def render_model_podium(comparison: pd.DataFrame) -> None:
    """Render the three strongest models as an enterprise winner podium."""

    ranked = comparison.sort_values("roc_auc", ascending=False).head(3).reset_index(drop=True)
    visual_order = [1, 0, 2] if len(ranked) == 3 else list(range(len(ranked)))
    medals = {1: "🥇", 2: "🥈", 3: "🥉"}
    labels = {1: "Champion", 2: "Runner-up", 3: "Third place"}
    cards = []
    for index in visual_order:
        model = ranked.iloc[index]
        rank = index + 1
        training_time = float(model.get("training_seconds", 0))
        winner_badge = '<div class="winner-badge">BEST MODEL</div>' if rank == 1 else ""
        cards.append(
            f'<div class="podium-card rank-{rank}">{winner_badge}'
            f'<div class="podium-medal">{medals[rank]}</div>'
            f'<div class="podium-rank">Rank {rank} · {labels[rank]}</div>'
            f'<div class="podium-name">{escape(str(model["model"]))}</div>'
            f'<div class="podium-score">{float(model["roc_auc"]):.2%}</div>'
            '<div class="podium-score-label">ROC-AUC SCORE</div>'
            '<div class="podium-stats">'
            f'<div class="podium-stat"><strong>{float(model["accuracy"]):.2%}</strong><span>Accuracy</span></div>'
            f'<div class="podium-stat"><strong>{float(model["f1"]):.3f}</strong><span>F1 Score</span></div>'
            f'<div class="podium-stat"><strong>{training_time:.0f}s</strong><span>Training</span></div>'
            "</div></div>"
        )
    st.markdown(f'<div class="podium">{"".join(cards)}</div>', unsafe_allow_html=True)


def comparison_page() -> None:
    hero(
        '<span class="page-mark comparison">▥</span><span>Model Comparison</span>',
        "Independent test-set performance across trained detectors",
        "comparison",
        "MODEL ARENA",
    )
    section_title("Evaluation Scoreboard")
    comparison = load_comparison()
    if comparison.empty:
        st.warning("No comparison results found. Run training first.")
        return
    render_model_podium(comparison)

    section_title("Model Recommendations by Use-Case")
    rec_col1, rec_col2 = st.columns(2)
    with rec_col1:
        st.markdown(
            '<div class="info-card" style="border-left: 4px solid #38BDF8; padding: 18px;">'
            '<div class="icon">🎯</div>'
            '<div class="title" style="font-size: 1.05rem; font-weight:800; color:#38BDF8;">Accuracy &amp; Complex Analysis</div>'
            '<div class="copy" style="font-size: 0.85rem; line-height: 1.6; color:#CBD5E1;">'
            '<strong>Recommended Models: Bidirectional LSTM / LSTM</strong><br>'
            '• Highest Precision (90.95%) and ROC-AUC (91.23%).<br>'
            '• Deep character-level bi-directional context matching.'
            '</div></div>',
            unsafe_allow_html=True,
        )
    with rec_col2:
        st.markdown(
            '<div class="info-card" style="border-left: 4px solid #22C55E; padding: 18px;">'
            '<div class="icon">⚡</div>'
            '<div class="title" style="font-size: 1.05rem; font-weight:800; color:#22C55E;">Real-Time Enterprise CSV Scanning</div>'
            '<div class="copy" style="font-size: 0.85rem; line-height: 1.6; color:#CBD5E1;">'
            '<strong>Recommended Models: XGBoost / GRU</strong><br>'
            '• Ultra-fast execution speed (4.9s bulk throughput).<br>'
            '• Zero false-positive rate on standard domain TLDs.'
            '</div></div>',
            unsafe_allow_html=True,
        )

    section_title("Complete Model Scoreboard")
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    display = comparison[["model", *metrics]].copy()
    best_index = display["roc_auc"].idxmax()
    display.insert(
        1,
        "status",
        ["🏆 BEST MODEL" if index == best_index else "Validated" for index in display.index],
    )
    styled = display.style.format({metric: "{:.4f}" for metric in metrics}).apply(
        lambda row: [
            "background-color: rgba(245,158,11,.16); color: #FCD34D; font-weight: 700"
            if row.name == best_index
            else ""
            for _ in row
        ],
        axis=1,
    )
    st.dataframe(styled, hide_index=True, width="stretch")
    section_title("Interactive Performance Comparison")
    left, right = st.columns(2)
    accuracy = px.bar(
        comparison,
        x="model",
        y="accuracy",
        color="accuracy",
        title="Accuracy",
        template="plotly_dark",
        color_continuous_scale="Blues",
    )
    roc = px.bar(
        comparison,
        x="model",
        y="roc_auc",
        color="roc_auc",
        title="ROC-AUC",
        template="plotly_dark",
        color_continuous_scale="Teal",
    )
    for figure in (accuracy, roc):
        figure.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(8,14,29,.35)",
            coloraxis_showscale=False,
            xaxis={"tickangle": -22},
        )
    left.plotly_chart(accuracy, width="stretch")
    right.plotly_chart(roc, width="stretch")


def analytics_page(repository: ModelRepository) -> None:
    hero(
        '<span class="page-mark analytics">⌁</span><span>Analytics</span>',
        "Evaluation curves, error distribution, and neural training history",
        "analytics",
        "INTELLIGENCE STUDIO",
    )
    section_title("Deep Evaluation Explorer")
    selected = st.selectbox(
        "Model",
        repository.model_names,
        format_func=lambda name: repository.registry["models"][name]["display_name"],
        key="analytics_model",
    )
    metadata = repository.registry["models"][selected]
    metrics = metadata["metrics"]
    matrix = metrics["confusion_matrix"]
    score_columns = st.columns(5)
    for column, (label, key) in zip(
        score_columns,
        [
            ("Accuracy", "accuracy"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1 Score", "f1"),
            ("ROC-AUC", "roc_auc"),
        ],
    ):
        column.metric(label, f"{metrics[key]:.2%}")
    tabs = st.tabs(
        [
            "Confusion Matrix",
            "ROC Curve",
            "Precision-Recall",
            "Training Curves",
            "Feature Distribution",
            "Model Performance",
        ]
    )
    with tabs[0]:
        figure = px.imshow(
            matrix,
            text_auto=True,
            x=["Legitimate", "DGA"],
            y=["Legitimate", "DGA"],
            labels={"x": "Predicted", "y": "Actual", "color": "Count"},
            color_continuous_scale="Blues",
            template="plotly_dark",
        )
        st.plotly_chart(figure, width="stretch")
    with tabs[1]:
        curve = metrics["roc_curve"]
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=curve["false_positive_rate"],
                y=curve["true_positive_rate"],
                name=f"ROC (AUC {metrics['roc_auc']:.4f})",
            )
        )
        figure.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], line={"dash": "dash"}, name="Random")
        )
        figure.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template="plotly_dark",
        )
        st.plotly_chart(figure, width="stretch")
    with tabs[2]:
        curve = metrics["precision_recall_curve"]
        figure = px.line(
            x=curve["recall"],
            y=curve["precision"],
            labels={"x": "Recall", "y": "Precision"},
            template="plotly_dark",
        )
        st.plotly_chart(figure, width="stretch")
    with tabs[3]:
        history = read_json(RESULTS_DIR / f"{selected}_history.json", {})
        if not history:
            st.info("Training curves apply to deep-learning models only.")
        else:
            epochs = list(range(1, len(history.get("loss", [])) + 1))
            left, right = st.columns(2)
            accuracy_frame = pd.DataFrame(
                {
                    "Epoch": epochs,
                    "Training": history.get("accuracy", []),
                    "Validation": history.get("val_accuracy", []),
                }
            ).melt("Epoch", var_name="Series", value_name="Accuracy")
            loss_frame = pd.DataFrame(
                {
                    "Epoch": epochs,
                    "Training": history.get("loss", []),
                    "Validation": history.get("val_loss", []),
                }
            ).melt("Epoch", var_name="Series", value_name="Loss")
            left.plotly_chart(
                px.line(
                    accuracy_frame,
                    x="Epoch",
                    y="Accuracy",
                    color="Series",
                    template="plotly_dark",
                ),
                width="stretch",
            )
            right.plotly_chart(
                px.line(
                    loss_frame,
                    x="Epoch",
                    y="Loss",
                    color="Series",
                    template="plotly_dark",
                ),
                width="stretch",
            )
    with tabs[4]:
        predictions = load_test_predictions()
        if predictions.empty or "domain" not in predictions:
            st.info("Test prediction data is unavailable.")
        else:
            feature_frame = predictions[["domain", "actual"]].copy()
            feature_frame["Domain Length"] = (
                feature_frame["domain"].astype(str).str.replace(".", "", regex=False).str.len()
            )
            feature_frame["Class"] = feature_frame["actual"].map(
                {0: "Legitimate", 1: "DGA"}
            )
            feature_figure = px.histogram(
                feature_frame,
                x="Domain Length",
                color="Class",
                nbins=55,
                barmode="overlay",
                opacity=0.72,
                color_discrete_map={"Legitimate": "#22C55E", "DGA": "#EF4444"},
                template="plotly_dark",
                title="Domain Length Distribution by Class",
            )
            feature_figure.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(8,14,29,.35)",
                yaxis_title="Domains",
            )
            st.plotly_chart(feature_figure, width="stretch")
    with tabs[5]:
        comparison = load_comparison()
        if comparison.empty:
            st.info("Model comparison data is unavailable.")
        else:
            long_metrics = comparison.melt(
                id_vars="model",
                value_vars=["accuracy", "precision", "recall", "f1", "roc_auc"],
                var_name="Metric",
                value_name="Score",
            )
            performance_figure = px.bar(
                long_metrics,
                x="model",
                y="Score",
                color="Metric",
                barmode="group",
                template="plotly_dark",
                color_discrete_sequence=[
                    "#2563EB",
                    "#38BDF8",
                    "#22C55E",
                    "#A78BFA",
                    "#F59E0B",
                ],
                title="All-model Metric Matrix",
            )
            performance_figure.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(8,14,29,.35)",
                xaxis={"tickangle": -22},
            )
            st.plotly_chart(performance_figure, width="stretch")


def settings_page(repository: ModelRepository) -> None:
    hero(
        '<span class="page-mark settings">⚙</span><span>Settings</span>',
        "Configure session-level detection and batch processing controls",
        "settings",
        "CONTROL CENTER",
    )
    section_title("Detection Policy")
    left, right = st.columns(2)
    with left:
        st.slider(
            "DGA classification threshold",
            min_value=0.10,
            max_value=0.90,
            step=0.05,
            key="detection_threshold",
            help="Domains at or above this probability are classified as DGA.",
        )
        st.caption(
            "Lower values increase sensitivity; higher values reduce false positives."
        )
    with right:
        st.select_slider(
            "Batch processing size",
            options=[100, 250, 500, 1000, 2500, 5000],
            key="batch_size",
            help="Number of domains processed in each batch.",
        )
        st.caption("Smaller batches use less memory; larger batches can be faster.")

    section_title("Security Configuration")
    status_columns = st.columns(4)
    status_columns[0].metric("Active Models", len(repository.model_names))
    status_columns[1].metric("Production Model", repository.registry["models"][repository.best_model_name]["display_name"])
    status_columns[2].metric(
        "Threshold", f"{st.session_state.detection_threshold:.0%}"
    )
    status_columns[3].metric("Data Processing", "Local Only")
    st.markdown(
        '<div class="status-row">'
        '<span class="status-badge success">✓ Model registry verified</span>'
        '<span class="status-badge success">✓ Local inference enabled</span>'
        '<span class="status-badge success">✓ No external API calls</span>'
        '<span class="status-badge">Session-scoped configuration</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    section_title("Session Management")
    if st.button("Clear prediction history"):
        st.session_state.prediction_history = []
        st.success("Prediction history cleared.")


def about_page(repository: ModelRepository) -> None:
    best = repository.registry["models"][repository.best_model_name]
    hero(
        '<span class="page-mark about">i</span><span>About</span>',
        "Architecture and operating details for DGA Shield AI",
        "about",
        "PLATFORM OVERVIEW",
    )
    section_title("Platform Intelligence")
    st.markdown(
        '<div class="info-grid">'
        '<div class="info-card"><div class="icon">🛡️</div>'
        '<div class="title">Enterprise DGA Defense</div>'
        '<div class="copy">Classifies legitimate and algorithmically generated domains '
        "using lexical ML and character-level recurrent neural networks.</div></div>"
        '<div class="info-card"><div class="icon">🗃️</div>'
        '<div class="title">Private Local Dataset</div>'
        '<div class="copy">Cleaned, de-duplicated and stratified data pipeline with no '
        "internet downloads or external domain transmission.</div></div>"
        '<div class="info-card"><div class="icon">🧠</div>'
        f'<div class="title">{best["display_name"]}</div>'
        f'<div class="copy">Production model · {best["validation_roc_auc"]:.4f} validation '
        f'ROC-AUC · {best["metrics"]["accuracy"]:.2%} test accuracy.</div></div>'
        '<div class="info-card"><div class="icon">⚡</div>'
        '<div class="title">Modern AI Stack</div>'
        '<div class="copy">Python · TensorFlow · Scikit-learn · XGBoost · Streamlit · '
        "Plotly interactive intelligence.</div></div></div>",
        unsafe_allow_html=True,
    )
    section_title("How DGA Shield AI Works")
    st.markdown(
        '<div class="workflow-shell"><div class="workflow-track">'
        '<div class="flow-node"><div class="flow-icon">🌐</div>'
        '<div class="flow-step">STEP 01</div><div class="flow-title">Domain Input</div>'
        '<div class="flow-copy">Single domain or CSV batch enters the secure scanner</div></div>'
        '<div class="flow-arrow">➜</div>'
        '<div class="flow-node"><div class="flow-icon">🧹</div>'
        '<div class="flow-step">STEP 02</div><div class="flow-title">Preprocessing</div>'
        '<div class="flow-copy">Lowercase, validation, cleaning and duplicate removal</div></div>'
        '<div class="flow-arrow">➜</div>'
        '<div class="flow-node ml"><div class="flow-icon">🧬</div>'
        '<div class="flow-step">STEP 03</div><div class="flow-title">AI Analysis</div>'
        '<div class="flow-copy">Lexical ML features plus character-level RNN intelligence</div></div>'
        '<div class="flow-arrow">➜</div>'
        '<div class="flow-node ml"><div class="flow-icon">🏆</div>'
        '<div class="flow-step">STEP 04</div><div class="flow-title">Best Model</div>'
        f'<div class="flow-copy">{escape(best["display_name"])} selected by validation ROC-AUC</div></div>'
        '<div class="flow-arrow">➜</div>'
        '<div class="flow-node"><div class="flow-icon">📡</div>'
        '<div class="flow-step">STEP 05</div><div class="flow-title">Risk Scoring</div>'
        '<div class="flow-copy">DGA probability, confidence and threat level calculated</div></div>'
        '<div class="flow-arrow">➜</div>'
        '<div class="flow-node verdict"><div class="flow-icon">🛡️</div>'
        '<div class="flow-step">STEP 06</div><div class="flow-title">Final Verdict</div>'
        '<div class="flow-copy">Legitimate or DGA result with analytics and export</div></div>'
        '</div><div class="flow-legend">'
        '<span class="status-badge">Logistic Regression</span>'
        '<span class="status-badge">Random Forest</span>'
        '<span class="status-badge">XGBoost</span>'
        '<span class="status-badge">RNN</span>'
        '<span class="status-badge">GRU</span>'
        '<span class="status-badge">LSTM</span>'
        '<span class="status-badge">BiLSTM</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    section_title("System Architecture")
    st.markdown(
        '<div class="model-banner"><div>'
        '<div class="name">Data → Feature Engineering → Model Registry → Secure Inference</div>'
        '<div class="meta">Data/ · src/ · models/ · results/ · app.py · train.py · predict.py</div>'
        '</div><div class="score">v1.0</div></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    initialize_state()
    st.sidebar.markdown(
        '<div class="brand-card"><div class="brand-name">🛡️ DGA Shield AI</div>'
        '<div class="brand-sub">ENTERPRISE THREAT INTELLIGENCE</div></div>',
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "Navigation",
        [
            "Dashboard",
            "Test Environment",
            "Production Environment",
            "Batch Detection",
            "Model Comparison",
            "Analytics",
            "Settings",
            "About",
        ],
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    st.sidebar.markdown(
        '<div style="padding:12px 13px;border:1px solid rgba(56,230,161,.2);'
        'border-radius:12px;background:rgba(21,120,88,.08);">'
        '<div style="color:#65eeb8;font-size:.76rem;font-weight:750;">'
        '● PROTECTION ACTIVE</div>'
        '<div style="color:#8297b8;font-size:.70rem;margin-top:5px;">'
        "Local inference · Private · Secure</div></div>",
        unsafe_allow_html=True,
    )
    try:
        repository = get_repository()
    except Exception as exc:
        hero(
            '<span class="page-mark dashboard">⬟</span><span>DGA Shield AI</span>',
            "Enterprise Domain Generation Algorithm Detection Platform"
            "<br><strong>Powered by Machine Learning &amp; Deep Learning</strong>",
        )
        st.error(str(exc))
        st.code("python train.py --sample-per-class 50000 --epochs 5")
        st.stop()

    pages = {
        "Dashboard": lambda: dashboard_page(repository),
        "Test Environment": lambda: test_page(repository),
        "Production Environment": lambda: production_page(repository),
        "Batch Detection": lambda: batch_page(repository),
        "Model Comparison": comparison_page,
        "Analytics": lambda: analytics_page(repository),
        "Settings": lambda: settings_page(repository),
        "About": lambda: about_page(repository),
    }
    pages[page]()
    footer()


if __name__ == "__main__":
    main()
