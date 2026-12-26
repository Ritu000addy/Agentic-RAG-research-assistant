from src.docintel.agent.graph import build_graph

app = build_graph()

for q in [
    "Which deep learning models are used for retinal layer segmentation in OCT?",
    "hi, what can you do?",
    "tell me about the results",
]:
    out = app.invoke({"question": q})
    print("\nQ:", q, "\nroute:", out["route"], "| confidence:", out["confidence"])
    print(out["answer"][:500])
    for s in out["sources"][:3]:
        print("  ", s["n"], s["title"][:60], "|", s["section"])