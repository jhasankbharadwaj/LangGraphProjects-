"""
main.py — CLI entry point to test the full graph without Streamlit.
Run: python main.py
"""

import uuid
from dotenv import load_dotenv

# load_dotenv MUST be called before any langchain import
load_dotenv()

from langchain_core.messages import HumanMessage
from src.graph import build_graph


def main():
    app = build_graph()

    # Concept 22: Each run gets a unique thread_id — isolates state per session
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print("\n🤖 Dev Buddy — CLI Mode")
    print("=" * 40)
    prompt = input("Describe your project: ").strip()
    if not prompt:
        print("No prompt given. Exiting.")
        return

    initial_state = {
        "messages": [HumanMessage(content=prompt)],
        "user_prompt": prompt,
        "iteration": 0,
        "file_plan": [],
        "file_specs": [],
        "critique": "",
        "human_feedback": None,
        "generated_files": {},
        "task_type": "build",
    }

    # ── STEP 1: Run until first breakpoint (before architect_node) ────────────
    print("\n⏳ Planner running...")
    app.invoke(initial_state, config)

    state = app.get_state(config)
    plan = state.values.get("file_plan", [])
    print(f"\n📋 File Plan ({len(plan)} files):")
    for f in plan:
        print(f"  - {f.get('filename')} — {f.get('purpose')}")

    # Concept 24: State Editing — inject feedback before resuming
    feedback = input("\nFeedback on plan (press Enter to approve): ").strip()
    if feedback:
        app.update_state(config, {"human_feedback": feedback})

    # ── STEP 2: Resume until second breakpoint (before coder_node) ───────────
    print("\n⏳ Architect + Critic running...")
    app.invoke(None, config)

    state = app.get_state(config)
    specs = state.values.get("file_specs", [])
    critique = state.values.get("critique", "")
    iteration = state.values.get("iteration", 0)
    print(f"\n📐 Spec ready. Critic result after {iteration} loop(s): {critique}")
    for s in specs:
        print(f"  - {s.get('filename')}")

    feedback = input("\nFeedback on spec (press Enter to approve): ").strip()
    if feedback:
        app.update_state(config, {"human_feedback": feedback, "iteration": 0})

    # ── STEP 3: Resume until third breakpoint (before save_node) ─────────────
    print("\n⏳ Coder generating files...")
    app.invoke(None, config)

    state = app.get_state(config)
    files = state.values.get("generated_files", {})
    print(f"\n💾 Generated {len(files)} files:")
    for fname in files:
        print(f"  - {fname}")

    confirm = input("\nSave files to disk? (yes/no): ").strip().lower()
    if confirm != "yes":
        print("Aborted. Files not saved.")
        return

    # ── STEP 4: Resume — save_node writes files to disk ──────────────────────
    app.invoke(None, config)
    print("\n✅ Done! Files saved to /generated folder.")

    # Concept 25: Time Travel — show all checkpoints
    print("\n🕒 Checkpoints:")
    for i, snap in enumerate(app.get_state_history(config)):
        print(f"  v{i+1} — next: {snap.next}")


if __name__ == "__main__":
    main()