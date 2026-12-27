import json, logging, os, sys
from types import SimpleNamespace as NS
from dotenv import load_dotenv
load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_ROUNDS = 5
CATEGORIES = ("billing", "shipping", "bug", "other")

ORDERS = {
    "A123": {"status": "delivered", "days_since_delivery": 3},
    "B456": {"status": "in_transit", "days_since_delivery": None},
    "C789": {"status": "delivered", "days_since_delivery": 12},
    "D111": {"status": "delivered", "days_since_delivery": 45},
    "E222": {"status": "delayed", "days_since_delivery": None},
}

def lookup_order(order_id: str):
    return ORDERS.get(order_id.upper(), {"error": "order not found"})

def classify_ticket_category(text: str):
    rules = {"bug": ["crash", "error", "bug", "broken link"],
             "billing": ["refund", "charge", "invoice", "payment", "money"],
             "shipping": ["ship", "deliver", "package", "tracking", "arrive"]}
    t = text.lower()
    scores = {c: sum(w in t for w in words) for c, words in rules.items()}
    best = max(scores, key=scores.get)
    return {"category": best if scores[best] else "other"}

def check_refund_eligibility(order_id: str):
    order = ORDERS.get(order_id.upper())
    if not order:
        return {"eligible": False, "reason": "order not found"}
    if order["status"] != "delivered":
        return {"eligible": False, "reason": "order not delivered yet"}
    if order["days_since_delivery"] > 30:
        return {"eligible": False, "reason": "outside 30-day window"}
    return {"eligible": True, "reason": "within 30-day window"}

def escalate_to_human(reason: str):
    return {"escalated": True, "reason": reason}

FUNCS = {f.__name__: f for f in (lookup_order, classify_ticket_category,
                                 check_refund_eligibility, escalate_to_human)}

def schema(name, description, arg):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": {arg: {"type": "string"}},
                           "required": [arg]}}}

TOOLS = [
    schema("lookup_order", "Get the delivery status of an order.", "order_id"),
    schema("classify_ticket_category", "Suggest a category from the ticket text.", "text"),
    schema("check_refund_eligibility", "Check if an order can be refunded. Use for any refund or money-back request.", "order_id"),
    schema("escalate_to_human", "Hand off a ticket that is unclear or that you cannot resolve.", "reason"),
]

SYSTEM = """You are a support ticket triage agent.
1. Call classify_ticket_category on the ticket text.
2. If there is an order ID, call lookup_order.
3. Always check order and refund status before replying about a refund.
4. If lookup_order returns "order not found", or the ticket is unclear, you MUST call escalate_to_human before writing your reply.
Never invent order details or promise anything the tools did not confirm.
The classifier is a hint; correct it if it is clearly wrong.
Final answer format:
Category: <billing|shipping|bug|other>
Reply: <2-4 sentence draft>"""

def run_ticket(client, ticket):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(ticket)}]
    used = []
    for _ in range(MAX_ROUNDS):
        msg = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS,
            tool_choice="auto", temperature=0).choices[0].message
        if not msg.tool_calls:
            return msg.content, used
        messages.append({"role": "assistant", "content": msg.content or "",
            "tool_calls": [{"id": c.id, "type": "function", "function": {
                "name": c.function.name, "arguments": c.function.arguments}}
                for c in msg.tool_calls]})
        for call in msg.tool_calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments)
                result = FUNCS[name](**args)
            except Exception as e:
                args, result = call.function.arguments, {"error": str(e)}
            used.append(name)
            print(f"  [tool] {name}({args}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result)})
    logging.warning("Ticket %s hit the %d-round cap", ticket["id"], MAX_ROUNDS)
    return "Category: other\nReply: Escalated to a human agent.", used

class LoopingClient:
    """Fake model that always asks for a tool, to test the cap without the API."""
    def __init__(self):
        self.chat = NS(completions=NS(create=self.create))
    def create(self, **_):
        call = NS(id="x", function=NS(name="classify_ticket_category",
                                      arguments='{"text": "??"}'))
        return NS(choices=[NS(message=NS(content=None, tool_calls=[call]))])

def main():
    if "--test-cap" in sys.argv:
        _, used = run_ticket(LoopingClient(), {"id": "CAP-TEST"})
        assert len(used) == MAX_ROUNDS
        print("Safety cap works: loop stopped.")
        return
    from groq import Groq
    client = Groq(max_retries=5)  # reads GROQ_API_KEY
    with open("tickets.json", encoding="utf-8") as f:
        tickets = json.load(f)
        
    escalations = 0
    ids = sys.argv[1:]
    if ids:
        tickets = [t for t in tickets if t["id"] in ids]
    
    for ticket in tickets:
        print(f"\n=== {ticket['id']}: {ticket['subject']} ===")
        answer, used = run_ticket(client, ticket)
        escalations += "escalate_to_human" in used
        print("Tools called:", ", ".join(used) or "none")
        print(answer)
    print(f"\nEscalated: {escalations}/{len(tickets)}")

if __name__ == "__main__":
    main()
