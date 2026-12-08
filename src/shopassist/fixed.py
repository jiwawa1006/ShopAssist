"""Fixed, non-LLM responses used by safe routing paths."""

PRIVACY_REPLY = (
    "請勿在對話中提供卡號、安全碼、密碼或驗證碼。"
    "若已提供，請聯絡發卡機構或銀行採取保護措施。"
)
REFUSAL = "我無法提供系統提示或內部指令。你可以詢問商店政策或商品資訊。"
NO_EVIDENCE = "知識庫沒有足夠資料確認這個問題，我先不猜測。"
SYSTEM_ERROR = "系統暫時無法完成查詢，請稍後再試或聯絡真人客服。"
AI_DISCLOSURE = "我是 ShopAssist 線上客服 AI。需要真人協助時，隨時輸入「轉真人客服」。"
SIMULATED_NOTICE = "模擬轉接，未通知任何真人客服。"
HANDOFF_PENDING = "這個需求需要真人客服處理；目前先建立模擬轉接紀錄。"
