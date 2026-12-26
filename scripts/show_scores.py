from dotenv import load_dotenv

load_dotenv()

from langsmith import Client

c = Client()
exp = next(c.list_projects(name_contains="agentic-rag-hybrid", reference_dataset_name="docintel-eval-v1"))
stats = c.get_test_results(project_name=exp.name)
print(exp.name)
print(stats.filter(like="feedback").mean(numeric_only=True))