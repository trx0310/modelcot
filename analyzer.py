# analyzer.py — LangChain + Tools （ 弱白名單 / 工具驅動理由 / 繁體）

import time
import re
from typing import List, Dict
from functools import lru_cache
from urllib.parse import urlparse

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from models import SimplePhishingAnalysis
# from tools import (
#     check_url_safety,
#     analyze_domain_age,
#     check_url_patterns,
#     extract_contact_info,
#     detect_language_anomaly,
# )

MODEL = "qwen3:8b"
BASE_URL = "http://127.0.0.1:11434/v1"
API_KEY = "ollama"

# ★ 弱白名單（不跳過分析，但限制理由）
SAFE_DOMAINS = [
    "google.com", "google.com.tw", "gstatic.com",
    "facebook.com", "microsoft.com", "github.com",
    "edu.tw", "gov.tw",
    "niu.edu.tw",
]

def is_safe_domain(url):
    host = urlparse(url).netloc.lower()
    return any(sd in host for sd in SAFE_DOMAINS)

# 工具結果 → Evidence Block
# def collect_tool_evidence(urls: List[str], visible: str) -> Dict[str, str]:
#     evidence = {}
#
#     # --------------------
#     # 1. 白名單提示（不直接判安全）
#     # --------------------
#     if urls and is_safe_domain(urls[0]):
#         evidence["白名單檢查"] = "官方安全域名（低風險）"
#
#     # --- URL 安全檢查 ---
#     if urls:
#         safety = check_url_safety.invoke({"url": urls[0]})
#         if safety:
#             evidence["URL 安全檢查"] = str(safety)
#
#     # --- 網域年齡（需傳 domain） ---
#     if urls:
#         domain = urlparse(urls[0]).netloc
#         age = analyze_domain_age.invoke({"domain": domain})
#         if age:
#             evidence["網域年齡檢查"] = str(age)
#
#     # --- URL 結構檢查 ---
#     patt = check_url_patterns.invoke({"urls": urls})
#     if patt:
#         evidence["可疑結構檢查"] = str(patt)
#
#     # --- 聯絡資訊提取 ---
#     cinfo = extract_contact_info.invoke({"text": visible})
#     if cinfo:
#         evidence["聯絡方式檢查"] = str(cinfo)
#
#     # --- 語言異常檢查 ---
#     lang = detect_language_anomaly.invoke({"text": visible})
#     if lang:
#         evidence["語言異常檢查"] = str(lang)
#
#     return evidence

def collect_tool_evidence(urls: List[str], visible: str) -> Dict[str, str]:
    # 已停用 tools，回傳空 evidence
    return {}

#  HTML 處理
def _extract_visible_text(html: str) -> str:
    html = re.sub(
        r"<(script|style|meta|link|noscript)[^>]*>.*?</\1>",
        "",
        html,
        flags=re.DOTALL
    )
    blocks = re.findall(r">(.*?)<", html)
    return "\n".join(x.strip() for x in blocks if x.strip())


def _find_urls(text: str) -> List[str]:
    return [m.group(1) for m in re.finditer(
        r"(?i)\b((?:https?://|www\.)\S+)", text
    )]

# ============ 雙階段 CoT（Chain of Thought）架構 ============

# 階段 1：高溫度 Deliberation（詳細推理，保存為內部文本）
@lru_cache(maxsize=4)
def _build_deliberation_chain():
    """
    第一階段：使用較高 temperature（0.7）生成詳細的 step-by-step 推理。
    模型會深入思考，列出所有可疑點、安全點，以及推理過程。
    """
    llm = ChatOpenAI(
        model=MODEL,
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=0.7,  # 高溫度：鼓勵多樣化推理
        max_tokens=512,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         """
你是一個資安分析 AI。現在進行【第一階段：詳細推理】。

你的任務是深入分析以下內容，列出：
1. 所有可疑特徵（若有）
2. 所有安全特徵（若有）
3. 詳細的推理過程（為何可疑／為何安全）
4. 最終判斷（是否為釣魚）

請逐點思考，不要簡短回答。
"""),

        ("human",
         """
=== 可見文字 ===
{visible_text}

=== URL ===
{urls}

=== 初步檢測結果 (Evidence) ===
{evidence}

請進行詳細的推理分析，列出所有理由和推理過程。
""")
    ])

    return prompt | llm


# 階段 2：低溫度決策（結構化輸出，使用第一階段推理結果）
@lru_cache(maxsize=4)
def _build_decision_chain():
    """
    第二階段：使用較低 temperature（0.1）基於第一階段推理生成最終 JSON。
    輸入包含：原始 evidence + 第一階段的推理結果。
    輸出：SimplePhishingAnalysis JSON。
    """
    llm = ChatOpenAI(
        model=MODEL,
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=0.1,  # 低溫度：確保輸出一致性
        max_tokens=256,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         """
你是一個資安分析 AI。現在進行【第二階段：最終決策】。

你已經完成了詳細推理（見下方「推理結果」），現在需要輸出最終的 JSON 判斷。

【輸出規則】
1. is_potential_phishing: true/false（是否釣魚）
2. explanation: 短理由（繁體中文）
   - 每點 ≤ 12 字
   - 最多三個理由，用「、」連接
   - 必須基於下方「推理結果」
   - 不得編造新資訊

【推理指引】
- 若推理結果傾向「有多個可疑特徵」→ is_potential_phishing = true
- 若推理結果傾向「特徵正常」或「官方安全域名」→ is_potential_phishing = false
- explanation 必須與推理結果一致
"""),

        ("human",
         """
=== 推理結果（第一階段） ===
{deliberation_result}

=== 原始 Evidence ===
{evidence}

=== 可見文字 ===
{visible_text}

=== URL ===
{urls}

請根據上述推理結果，輸出最終的 JSON 判斷。
""")
    ])

    return prompt | llm.with_structured_output(SimplePhishingAnalysis)

# 主分析流程：雙階段 CoT
def analyze_deep(text: str) -> dict:
    start = time.time()

    visible = _extract_visible_text(text)
    urls = _find_urls(text)
    urls_str = "\n".join(urls[:10]) if urls else "（無網址）"

    # Collect Evidence（目前為空，因為 tools 已停用）
    evidence_dict = collect_tool_evidence(urls, visible)
    evidence_text = (
        "\n".join(f"{k}: {v}" for k, v in evidence_dict.items())
        if evidence_dict else
        "（目前無工具檢測資訊）"
    )

    # ============ 階段 1：詳細推理（Deliberation） ============
    deliberation_chain = _build_deliberation_chain()
    
    try:
        deliberation_response = deliberation_chain.invoke({
            "visible_text": visible[:3000],
            "urls": urls_str,
            "evidence": evidence_text,
        })
        # 提取推理結果（可能是 AIMessage 或其他格式）
        deliberation_result = (
            deliberation_response.content
            if hasattr(deliberation_response, "content")
            else str(deliberation_response)
        )
    except Exception as e:
        deliberation_result = f"[推理失敗] {str(e)}"

    # ============ 階段 2：最終決策（Decision） ============
    decision_chain = _build_decision_chain()
    
    try:
        decision_response = decision_chain.invoke({
            "deliberation_result": deliberation_result,
            "evidence": evidence_text,
            "visible_text": visible[:3000],
            "urls": urls_str,
        })
        parsed = (
            decision_response.model_dump()
            if hasattr(decision_response, "model_dump")
            else dict(decision_response)
        )
    except Exception as e:
        parsed = {
            "is_potential_phishing": False,
            "explanation": f"分析失敗：{str(e)}"
        }

    # --- explanation：拆解 → 去雜訊 → 三項 → 以「、」合併 ---
    raw = parsed.get("explanation", "")
    parts = re.split(r"[\n、,，]+", raw)
    parts = [p.strip("- ").strip() for p in parts if p.strip()]
    parts = parts[:3]
    explanation_final = "、".join(parts) if parts else "未發現可疑特徵"

    elapsed = round(time.time() - start, 2)

    return {
        "is_potential_phishing": parsed.get("is_potential_phishing", False),
        "explanation": explanation_final,
        "elapsed_time": elapsed,
        # 可選：返回推理過程（用於調試）
        # "deliberation": deliberation_result,
    }
