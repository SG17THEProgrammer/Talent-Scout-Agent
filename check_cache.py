from scout import tools

args = {"what": "Full Stack Developer", "where": "Gurgaon", "country": "in",
        "max_days_old": 30, "page": 1, "results_per_page": 50}
r1 = tools.search_jobs.invoke(args)
r2 = tools.search_jobs.invoke(args)
print("1st call from_cache:", r1.get("from_cache"), "| postings:", len(r1["postings"]))
print("2nd call from_cache:", r2.get("from_cache"))