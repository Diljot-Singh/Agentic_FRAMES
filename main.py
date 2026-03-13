from dotenv import load_dotenv
from dataset import load_frames_sample
from agent import run_agent
load_dotenv()


def main():
    print("Loading dataset...")
    samples = load_frames_sample(n=5, reasoning_type="Multiple constraints")
    print(f"Loaded {len(samples)} samples\n")

    for i, row in enumerate(samples):
        prompt = row["Prompt"]
        ground_truth = row["Answer"]

        print(f"\n{'='*60}")
        print(f"[{i+1}] QUESTION: {prompt}")
        print(f"GROUND TRUTH: {ground_truth}")

        print("Running agent...")
        result = run_agent(prompt)

        print(f"AGENT ANSWER: {result['answer']}")
        print(f"STEPS TAKEN:  {result['steps']}")

if __name__ == "__main__":
    main()
