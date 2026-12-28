from pathlib import Path
import nbformat as nbf

PROJECT = Path(__file__).resolve().parents[1]
CLEAN = PROJECT / "02_cleaned_datasets"
ANALYSIS = PROJECT / "03_Python_Analysis"
VIZ = PROJECT / "04_Visualizations"
REPORTS = PROJECT / "05_Reports"

for folder in (ANALYSIS, VIZ, REPORTS):
    folder.mkdir(parents=True, exist_ok=True)

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md("""# CareerPulse Analytics

**Portfolio project:** Indian technology job market analysis

This notebook analyzes job opportunities and technology demand for fresher and entry-level job seekers. It uses only the three permitted project datasets and preserves the original source files.
""")

md("""## 1. Project Introduction

CareerPulse Analytics studies job postings, skills demand, and stated salary benchmarks for the Indian technology market. The primary analytical audience is Indian fresher and entry-level job seekers.
""")

md("""## 2. Business Problem

Candidates need evidence-based answers to where target roles are available, which skills are in demand, how seniority affects opportunity, and how salary varies across roles and experience levels.
""")

md("""## 3. Analytical Objectives

1. Identify demand for Data Analyst, Data Scientist, and AI/ML Engineer roles.
2. Compare entry-level, internship, associate, and experienced opportunities.
3. Identify top locations and employment patterns.
4. Summarize the most demanded technical skills.
5. Benchmark salaries by role family and experience level.
6. Test whether salary and skills aggregates provide a valid descriptive association.
""")

code("""from pathlib import Path

import numpy as np
import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "figure.autolayout": True})

project_dir = Path.cwd().resolve()
if project_dir.name.lower() == "03_python_analysis":
    project_dir = project_dir.parent

clean_dir = project_dir / "02_cleaned_datasets"
viz_dir = project_dir / "04_Visualizations"
reports_dir = project_dir / "05_Reports"
viz_dir.mkdir(parents=True, exist_ok=True)
reports_dir.mkdir(parents=True, exist_ok=True)

print("Project directory:", project_dir)
""")

md("""## 4. Dataset Overview

The permitted sources are:

- `scraped_jobs.json` and the derived cleaned job postings workbook
- `jobspiq-skills-demand-india.csv` and the cleaned workbook
- `jobspiq-tech-salaries-stated-india.csv` and the cleaned workbook

No additional datasets are used.
""")

code("""jobs_df = pd.read_excel(clean_dir / "scraped_jobs_cleaned.xlsx")
skills_df = pd.read_excel(clean_dir / "jobspiq-skills-demand-india_cleaned.xlsx")
salary_df = pd.read_excel(clean_dir / "jobspiq-tech-salaries-stated-india_cleaned.xlsx")

print("Jobs:", jobs_df.shape)
print("Skills:", skills_df.shape)
print("Salary:", salary_df.shape)
print("\\nJob columns:", jobs_df.columns.tolist())
print("Skills columns:", skills_df.columns.tolist())
print("Salary columns:", salary_df.columns.tolist())
""")

md("""## 5. Data Loading

The notebook loads the existing cleaned workbooks rather than raw datasets. Relative project paths keep the analysis portable within the workspace.
""")

md("""## 6. Data Cleaning

Cleaning is limited to removing one workbook artifact, trimming text, normalizing whitespace, and creating derived analytical columns. Original source values are preserved.
""")

code("""jobs_clean = jobs_df.drop(columns=[c for c in jobs_df.columns if str(c).startswith("Unnamed:")], errors="ignore").copy()

text_columns = ["title", "company", "location", "description", "seniority_level",
                "employment_type", "job_function", "industry", "role_family_hint",
                "city", "state", "country"]
for column in text_columns:
    if column in jobs_clean:
        jobs_clean[column] = jobs_clean[column].replace(r"^\\s*$", np.nan, regex=True)

for column in ["title", "location", "seniority_level", "employment_type", "company"]:
    if column in jobs_clean:
        jobs_clean[column] = jobs_clean[column].astype("string").str.strip()

jobs_clean["title_norm"] = jobs_clean["title"].fillna("").str.lower().str.replace(r"\\s+", " ", regex=True)

print("Clean jobs shape:", jobs_clean.shape)
print("Duplicate full rows:", jobs_clean.duplicated().sum())
""")

md("""## 7. Data Quality Assessment

Missing values and duplicates are reported before derived analysis. No missing values are invented or silently filled.
""")

code("""quality_tables = {
    "jobs_missing": jobs_clean.isna().sum().rename("missing_count").to_frame(),
    "jobs_duplicates": pd.DataFrame({"duplicate_full_rows": [jobs_clean.duplicated().sum()]}),
    "skills_missing": skills_df.isna().sum().rename("missing_count").to_frame(),
    "salary_missing": salary_df.isna().sum().rename("missing_count").to_frame(),
}

print("Job missing values:")
print(jobs_clean.isna().sum())
print("\\nDuplicate job rows:", jobs_clean.duplicated().sum())
print("Duplicate skill rows:", skills_df.duplicated().sum())
print("Duplicate salary rows:", salary_df.duplicated().sum())
print("\\nInvalid/nonpositive salary benchmark rows:",
      ((salary_df["lower_quartile_lpa"] <= 0) | (salary_df["median_lpa"] <= 0) | (salary_df["upper_quartile_lpa"] <= 0)).sum())
""")

md("""## 8. Job Postings EDA

The analysis recalculates distributions from the actual dataset rather than using previously observed counts.
""")

code("""seniority_counts = jobs_clean["seniority_level"].value_counts(dropna=False)
employment_counts = jobs_clean["employment_type"].value_counts(dropna=False)
role_hint_counts = jobs_clean["role_family_hint"].value_counts(dropna=False)

print("Seniorities:")
print(seniority_counts)
print("\\nEmployment types:")
print(employment_counts)
print("\\nRole-family hints:")
print(role_hint_counts)

india_mask = jobs_clean["location"].str.contains("India", case=False, na=False)
india_jobs = jobs_clean.loc[india_mask].copy()
other_confirmed = len(jobs_clean) - len(india_jobs)

print("\\nTotal postings:", len(jobs_clean))
print("Explicit India-labelled postings:", len(india_jobs))
print("Other/unconfirmed postings:", other_confirmed)
print("\\nTop 15 Indian locations:")
print(india_jobs["location"].value_counts().head(15))

# Save immediate India filter as a derived dataset.
india_jobs.to_csv(clean_dir / "india_jobs_explicit.csv", index=False)
""")

md("""The India filter identifies locations that explicitly contain “India”. It does not prove that every posting without that text is international or that all Indian postings were labelled explicitly.
""")

md("""## 9. Target Role Classification

Classification rules are applied to normalized job titles with priority:

1. AI/ML Engineer: ML engineer, AI/ML, artificial intelligence, GenAI, deep learning, computer vision, NLP, or machine learning scientist.
2. Data Scientist: titles containing data scientist or data science.
3. Data Analyst: titles containing data analyst or data analytics.
4. Other: no matching target-role phrase.

Mixed titles are classified once by priority to avoid double counting. “Machine Learning Engineer / Data Scientist” is assigned to AI/ML Engineer. Seniority remains independent of role classification.
""")

code("""ai_ml_pattern = r"machine learning|ml engineer|ai.?ml|artificial intelligence|genai|deep learning|computer vision|\bnlp\b|machine learning scientist"
data_science_pattern = r"\bdata science\b|\bdata scientist\b"
data_analyst_pattern = r"\bdata analyst\b|\bdata analytics\b"

ai_ml_mask = jobs_clean["title_norm"].str.contains(ai_ml_pattern, regex=True, case=False, na=False)
data_science_mask = jobs_clean["title_norm"].str.contains(data_science_pattern, regex=True, case=False, na=False)
data_analyst_mask = jobs_clean["title_norm"].str.contains(data_analyst_pattern, regex=True, case=False, na=False)

jobs_clean["standardized_role"] = np.select(
    [ai_ml_mask, data_science_mask, data_analyst_mask],
    ["AI/ML Engineer", "Data Scientist", "Data Analyst"],
    default="Other"
)
role_counts = jobs_clean["standardized_role"].value_counts()
role_pct = jobs_clean["standardized_role"].value_counts(normalize=True).mul(100).round(2)

role_summary = pd.DataFrame({"postings": role_counts, "percentage": role_pct}).fillna(0)
print(role_summary)

jobs_clean.to_csv(reports_dir / "job_role_classification.csv", index=False)
""")

md("""## 10. Employment Type Analysis

Employment opportunities are summarized overall and by standardized role.
""")

code("""employment_by_role = pd.crosstab(jobs_clean["standardized_role"], jobs_clean["employment_type"], dropna=False)
print(employment_by_role)

employment_by_role.to_csv(reports_dir / "employment_by_role.csv")

fig, ax = plt.subplots(figsize=(9, 5))
employment_counts.sort_values(ascending=True).plot(kind="barh", ax=ax, color="#4C78A8")
ax.set_title("Employment Type Distribution")
ax.set_xlabel("Number of Job Postings")
ax.set_ylabel("Employment Type")
fig.tight_layout()
fig.savefig(viz_dir / "employment_type_distribution.png")
plt.close(fig)
""")

md("""## 11. Seniority and Experience Analysis

Internship and Entry level are reported separately. Associate is not assumed to mean fresher. Experienced opportunities include Mid-Senior, Director, and Executive categories; missing “Not Applicable” values are reported rather than treated as entry-level.
""")

code("""seniority_role = pd.crosstab(jobs_clean["standardized_role"], jobs_clean["seniority_level"], dropna=False)
print(seniority_role)

experienced = {"Mid-Senior level", "Director", "Executive"}
jobs_clean["experience_group"] = np.select(
    [
        jobs_clean["seniority_level"].eq("Internship"),
        jobs_clean["seniority_level"].eq("Entry level"),
        jobs_clean["seniority_level"].eq("Associate"),
        jobs_clean["seniority_level"].isin(list(experienced)),
    ],
    ["Internship", "Entry level", "Associate", "Experienced"],
    default="Not Applicable / Missing"
)

experience_counts = jobs_clean["experience_group"].value_counts()
print("\\nExperience group:")
print(experience_counts)

seniority_role.to_csv(reports_dir / "seniority_by_role.csv")
experience_counts.to_frame("postings").to_csv(reports_dir / "experience_group_summary.csv")

fig, ax = plt.subplots(figsize=(9, 5))
seniority_counts.sort_values(ascending=True).plot(kind="barh", ax=ax, color="#F28E2B")
ax.set_title("Job Postings by Seniority")
ax.set_xlabel("Number of Job Postings")
ax.set_ylabel("Seniority Level")
fig.tight_layout()
fig.savefig(viz_dir / "seniority_distribution.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
experience_counts.sort_values(ascending=True).plot(kind="barh", ax=ax, color="#59A14F")
ax.set_title("Entry-Level, Associate, and Experienced Opportunities")
ax.set_xlabel("Number of Job Postings")
ax.set_ylabel("Experience Group")
fig.tight_layout()
fig.savefig(viz_dir / "entry_vs_experienced.png")
plt.close(fig)
""")

md("""## 12. Geographic Analysis

The location column is richer than separate city/state/country fields. Only explicit India-labelled rows are used for Indian-location summaries. Derived city/state columns do not overwrite the original values.
""")

code("""india_jobs = jobs_clean.loc[india_mask].copy()

def normalize_indian_location(location):
    text = str(location)
    text = text.replace("Bangalore", "Bengaluru")
    return text

india_jobs["normalized_location"] = india_jobs["location"].map(normalize_indian_location)

known_cities = [
    "Bengaluru", "Hyderabad", "Mumbai", "Chennai", "Pune", "Ahmedabad",
    "Jaipur", "Kolkata", "Kochi", "Noida", "Gurugram", "Gurgaon",
    "Navi Mumbai", "Delhi"
]

def derive_city(location):
    text = str(location).replace("Bangalore", "Bengaluru")
    for city in known_cities:
        if city.lower() in text.lower():
            return city
    return "Other / Not separated"

india_jobs["derived_city"] = india_jobs["location"].map(derive_city)

state_map = {
    "Karnataka": "Karnataka", "Telangana": "Telangana", "Maharashtra": "Maharashtra",
    "Tamil Nadu": "Tamil Nadu", "Gujarat": "Gujarat", "Rajasthan": "Rajasthan",
    "West Bengal": "West Bengal", "Kerala": "Kerala", "Uttar Pradesh": "Uttar Pradesh",
    "Haryana": "Haryana", "Delhi": "Delhi"
}

def derive_state(location):
    text = str(location)
    for key, value in state_map.items():
        if key.lower() in text.lower():
            return value
    return "Other / Not separated"

india_jobs["derived_state"] = india_jobs["location"].map(derive_state)

top_india_locations = india_jobs["normalized_location"].value_counts().head(15)
top_india_cities = india_jobs["derived_city"].value_counts().head(15)
top_india_states = india_jobs["derived_state"].value_counts().head(15)

print("Top Indian locations:")
print(top_india_locations)
print("\\nTop derived cities:")
print(top_india_cities)
print("\\nTop derived states:")
print(top_india_states)

top_india_locations.to_frame("postings").to_csv(reports_dir / "top_india_locations.csv")
top_india_cities.to_frame("postings").to_csv(reports_dir / "top_india_cities.csv")
top_india_states.to_frame("postings").to_csv(reports_dir / "top_india_states.csv")

role_location = pd.crosstab(india_jobs["standardized_role"], india_jobs["normalized_location"])
role_location.to_csv(reports_dir / "target_role_by_india_location.csv")

fig, ax = plt.subplots(figsize=(9, 6))
top_india_locations.sort_values(ascending=True).plot(kind="barh", ax=ax, color="#76B7B2")
ax.set_title("Top 15 Explicit India-Labelled Job Locations")
ax.set_xlabel("Number of Job Postings")
ax.set_ylabel("Location")
fig.tight_layout()
fig.savefig(viz_dir / "top_indian_locations.png")
plt.close(fig)
""")

md("""## 13. Skills Demand Analysis

Skills are examined using active job counts and share of technology jobs. The 76 skills are not role-specific in this dataset.
""")

code("""skills_clean = skills_df.copy()
for column in ["skill", "page_url", "attribution"]:
    if column in skills_clean:
        skills_clean[column] = skills_clean[column].astype("string").str.strip()

def assign_category(skill):
    skill_lower = str(skill).lower()
    if any(key in skill_lower for key in ["python", "sql", "java", "javascript", "typescript", "c#", ".net", "c++", "node", "php", "golang", "scala", "kotlin", "swift", "rust", "react", "angular", "django", "flask", "flutter"]):
        return "Programming / Development"
    if any(key in skill_lower for key in ["sql", "oracle", "postgresql", "mysql", "sql server", "mongodb", "snowflake", "elasticsearch", "redis", "hadoop", "spark"]):
        return "Database / Data Platform"
    if any(key in skill_lower for key in ["power bi", "tableau", "grafana"]):
        return "Data Visualization / BI"
    if any(key in skill_lower for key in ["machine learning", "generative ai", "llm", "rag", "nlp", "deep learning", "tensorflow", "pytorch", "computer vision", "langchain", "openai"]):
        return "Machine Learning / AI"
    if any(key in skill_lower for key in ["aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "ci/cd", "terraform", "devops", "jenkins", "linux", "ansible", "prometheus"]):
        return "Cloud / DevOps"
    return "Other / General"

skills_clean["category"] = skills_clean["skill"].map(assign_category)

top20_skills = skills_clean.nlargest(20, "active_jobs")
category_demand = skills_clean.groupby("category", dropna=False)["active_jobs"].sum().sort_values(ascending=False)

print("Top 20 skills:")
print(top20_skills[["rank", "skill", "active_jobs", "share_of_tech_jobs_pct"]].to_string(index=False))
print("\\nCategory demand:")
print(category_demand)

top20_skills.to_csv(reports_dir / "top20_skills.csv", index=False)
category_demand.to_frame("active_jobs").to_csv(reports_dir / "skill_category_demand.csv")

fig, ax = plt.subplots(figsize=(10, 7))
top20 = top20_skills.sort_values("active_jobs", ascending=True)
ax.barh(top20["skill"], top20["active_jobs"], color="#4C78A8")
ax.set_title("Top 20 Demanded Technical Skills")
ax.set_xlabel("Active Job Count")
ax.set_ylabel("Skill")
fig.tight_layout()
fig.savefig(viz_dir / "top_20_demanded_skills.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 6))
category_demand.sort_values(ascending=True).plot(kind="barh", ax=ax, color="#B07AA1")
ax.set_title("Aggregate Skill Demand by Category")
ax.set_xlabel("Sum of Active Job Counts")
ax.set_ylabel("Category")
fig.tight_layout()
fig.savefig(viz_dir / "skill_category_demand.png")
plt.close(fig)
""")

md("""## 14. Salary Analysis

Salary values are in lakhs per annum (LPA). The dataset contains aggregate role, experience, and skill benchmarks, not individual employee or job records. Thus a true salary distribution of individuals cannot be reconstructed. Quartiles are used to compare benchmarks.
""")

code("""salary_clean = salary_df.copy()
salary_clean["group"] = salary_clean["group"].astype("string").str.strip()

valid_salary = salary_clean[
    salary_clean["lower_quartile_lpa"].ge(0)
    & salary_clean["median_lpa"].ge(0)
    & salary_clean["upper_quartile_lpa"].ge(0)
].copy()

overall = valid_salary.loc[valid_salary["group_type"].eq("overall")].copy()
experience_salary = valid_salary.loc[valid_salary["group_type"].eq("experience")].copy()
role_salary = valid_salary.loc[valid_salary["group_type"].eq("role_family")].copy()
skill_salary = valid_salary.loc[valid_salary["group_type"].eq("skill")].copy()

print("Overall salary benchmark:")
print(overall[["group", "stated_salaries", "lower_quartile_lpa", "median_lpa", "upper_quartile_lpa"]].to_string(index=False))
print("\\nExperience salary benchmarks:")
print(experience_salary[["group", "stated_salaries", "lower_quartile_lpa", "median_lpa", "upper_quartile_lpa"]].to_string(index=False))
print("\\nRole-family salary benchmarks:")
print(role_salary[["group", "stated_salaries", "lower_quartile_lpa", "median_lpa", "upper_quartile_lpa"]].to_string(index=False))

overall.to_csv(reports_dir / "salary_overall.csv", index=False)
experience_salary.to_csv(reports_dir / "salary_by_experience.csv", index=False)
role_salary.to_csv(reports_dir / "salary_by_role_family.csv", index=False)
skill_salary.to_csv(reports_dir / "salary_by_skill.csv", index=False)

# Overall aggregate quartile chart.
if not overall.empty:
    row = overall.iloc[0]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hlines(1, row["lower_quartile_lpa"], row["upper_quartile_lpa"], color="#4C78A8", linewidth=12)
    ax.scatter(row["median_lpa"], 1, color="#E45756", s=120, zorder=3)
    ax.set_yticks([1])
    ax.set_yticklabels(["All tech roles"])
    ax.set_title("Overall Stated Salary Benchmark (LPA)")
    ax.set_xlabel("Annual Salary (LPA)")
    fig.tight_layout()
    fig.savefig(viz_dir / "salary_distribution_benchmark.png")
    plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 6))
role_sorted = role_salary.sort_values("median_lpa")
ax.barh(role_sorted["group"], role_sorted["median_lpa"], color="#59A14F")
ax.set_title("Median Stated Salary by Role Family")
ax.set_xlabel("Median Annual Salary (LPA)")
ax.set_ylabel("Role Family")
fig.tight_layout()
fig.savefig(viz_dir / "salary_comparison_by_role.png")
plt.close(fig)

experience_order = {"1 years": 1, "4 years": 4, "8 years": 8, "9+ years": 9}
experience_plot = experience_salary.assign(sort_year=experience_salary["group"].map(experience_order)).sort_values("sort_year")
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(experience_plot["group"], experience_plot["median_lpa"], marker="o", color="#F28E2B", linewidth=2)
ax.set_title("Median Stated Salary by Experience")
ax.set_xlabel("Experience")
ax.set_ylabel("Median Annual Salary (LPA)")
fig.tight_layout()
fig.savefig(viz_dir / "salary_comparison_by_experience.png")
plt.close(fig)
""")

md("""## 15. Skills and Salary Association

The salary dataset includes aggregate salary benchmarks for individual skills and the skills dataset includes aggregate demand for the same skill names. Matching records can be analyzed descriptively, but they do not represent the same jobs or workers. No causal claim is made.
""")

code("""skills_salary_join = skills_clean.merge(
    skill_salary,
    left_on="skill",
    right_on="group",
    how="inner",
    validate="one_to_one"
)

print("Matched skill-level aggregate records:", len(skills_salary_join))
print(skills_salary_join[["skill", "active_jobs", "median_lpa", "stated_salaries"]].sort_values("median_lpa", ascending=False).to_string(index=False))

if len(skills_salary_join) >= 2:
    corr = skills_salary_join["active_jobs"].corr(skills_salary_join["median_lpa"])
    print("\\nDemand vs median salary correlation:", round(corr, 3))
else:
    corr = np.nan
    print("\\nInsufficient matching skill records for correlation.")

skills_salary_join.to_csv(reports_dir / "skills_salary_aggregate_join.csv", index=False)

if not skills_salary_join.empty:
    plot_join = skills_salary_join.nlargest(15, "median_lpa").sort_values("median_lpa")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(plot_join["skill"], plot_join["median_lpa"], color="#E45756")
    ax.set_title("Median Salary Benchmark for Matched Skills")
    ax.set_xlabel("Median Annual Salary (LPA)")
    ax.set_ylabel("Skill")
    fig.tight_layout()
    fig.savefig(viz_dir / "skills_salary_association.png")
    plt.close(fig)
""")

md("""## 16. Data Visualizations

Charts are saved as 300-dpi PNG files in `04_Visualizations`.
""")

code("""# Target-role chart
fig, ax = plt.subplots(figsize=(9, 5))
role_counts.sort_values(ascending=True).plot(kind="barh", ax=ax, color="#E45756")
ax.set_title("Job Postings by Standardized Target Role")
ax.set_xlabel("Number of Job Postings")
ax.set_ylabel("Standardized Role")
fig.tight_layout()
fig.savefig(viz_dir / "job_postings_by_target_role.png")
plt.close(fig)

print("Visualization files:")
for file in sorted(viz_dir.glob("*.png")):
    print(file.name)
""")

md("""## 17. Key Findings

Key findings are generated from the actual data and summarized in the final Markdown report. No previously observed counts are hardcoded.
""")

code("""key_findings = pd.DataFrame({
    "metric": [
        "total_job_postings",
        "explicit_india_postings",
        "unconfirmed_postings",
        "top_skill",
        "top_skill_active_jobs",
        "top_role",
        "top_role_postings",
        "overall_median_lpa",
        "matched_skills_salary_records",
        "demand_salary_correlation",
    ],
    "value": [
        len(jobs_clean),
        len(india_jobs),
        len(jobs_clean) - len(india_jobs),
        skills_clean.sort_values("active_jobs", ascending=False).iloc[0]["skill"],
        int(skills_clean["active_jobs"].max()),
        role_counts.idxmax(),
        int(role_counts.max()),
        float(overall["median_lpa"].iloc[0]) if not overall.empty else np.nan,
        len(skills_salary_join),
        corr if "corr" in locals() else np.nan,
    ]
})

key_findings.to_csv(reports_dir / "main_analytical_summary.csv", index=False)
print(key_findings.to_string(index=False))
""")

md("""## 18. Business Insights

- Target role and seniority distributions show where opportunities are concentrated.
- The skill-demand ranking helps candidates prioritize practical skills.
- Salary benchmarks should be interpreted as aggregate market values, not guaranteed compensation.
- Geographic summaries depend on explicit location text and should not be treated as a complete census.
""")

md("""## 19. Dataset Limitations

- The job-postings dataset contains a mixture of locations and large missingness in country/city/state fields.
- The “India” filter is explicit-text-based and may miss locations not containing India.
- Job postings do not provide reliable individual salary observations.
- Salary and skills data are aggregate, time-windowed benchmarks.
- Skill-demand and skill-salary records are not linked to individual jobs, so skill-salary associations are descriptive only.
- Classification is title-based and may misclassify ambiguous or mixed titles.
- Missing seniority values limit entry-level and experienced comparisons.
""")

md("""## 20. Conclusion

This notebook completes descriptive job-market, skill-demand, geographic, experience, and salary analysis within the permitted datasets. Power BI dashboards or further individual-level analysis would require additional compatible data and should not be inferred here.
""")

code('''# Final report and validation summary.
top_skill_row = skills_clean.sort_values("active_jobs", ascending=False).iloc[0]
top_location = top_india_locations.index[0] if len(top_india_locations) else "Unavailable"

top_role_postings = int(role_counts.max())
correlation_text = f"{corr:.3f}" if pd.notna(corr) else "Not available"

report = f"""# CareerPulse Analytics - Findings Report

## Executive Summary
- **Job postings analyzed:** {len(jobs_clean):,}
- **Explicit India-labelled postings:** {len(india_jobs):,}
- **Unconfirmed postings:** {len(jobs_clean) - len(india_jobs):,}
- **Top demanded skill:** {top_skill_row['skill']} ({int(top_skill_row['active_jobs']):,} active jobs)
- **Top standardized role:** {role_counts.idxmax()} ({top_role_postings:,} postings)

## Target Role Findings
{role_summary.reset_index().rename(columns={'index': 'role'}).to_string(index=False)}

## Job Opportunity Findings
- Entry-level postings: {int(jobs_clean['seniority_level'].eq('Entry level').sum())}
- Internship postings: {int(jobs_clean['seniority_level'].eq('Internship').sum())}
- Associate postings: {int(jobs_clean['seniority_level'].eq('Associate').sum())}
- Mid-Senior postings: {int(jobs_clean['seniority_level'].eq('Mid-Senior level').sum())}
- Director postings: {int(jobs_clean['seniority_level'].eq('Director').sum())}
- Executive postings: {int(jobs_clean['seniority_level'].eq('Executive').sum())}

## Geographic Findings
- The top explicit Indian location is **{top_location}**.
- Bengaluru and Bangalore are normalized to Bengaluru only in derived location/city fields.
- Geographic summaries are limited by missing country, city, and state values.

## Skills Findings
- {top_skill_row['skill']} is the top-demanded skill in the available skill-demand aggregate.
- Python, SQL, cloud, DevOps, machine learning, and AI skills appear prominently in the ranking.
- The skills dataset does not provide role-specific skill demand.

## Salary Findings
"""

if not overall.empty:
    report += f"- Overall median stated salary: **{overall.iloc[0]['median_lpa']:.1f} LPA**.\\n"
if not role_salary.empty:
    top_role_salary = role_salary.sort_values("median_lpa", ascending=False).iloc[0]
    report += f"- Highest role-family median benchmark: **{top_role_salary['group']}** at **{top_role_salary['median_lpa']:.1f} LPA**.\\n"
if not experience_salary.empty:
    report += "- Experience benchmarks increase with the reported experience groups in the aggregate data.\\n"

report += f"""
## Skills and Salary Association
- Matching aggregate skill records: {len(skills_salary_join)}
- Demand-versus-median-salary correlation: {correlation_text}
- This is a descriptive skill-level association, not evidence that a skill causes higher pay.

## Limitations
- The explicit India filter does not cover every possible Indian posting.
- Missing location fields and seniority values reduce confidence.
- Salary data is aggregate and stated, not verified individual compensation.
- No compatible individual-level skill-salary observations are available.
- Ambiguous or mixed titles may affect role classification.

## Remaining Work
- Optional Power BI dashboarding.
- Optional validation with a richer, compatible individual-level job dataset.
"""

(reports_dir / "CareerPulse_Analytics_Report.md").write_text(report, encoding="utf-8")

# Validation outputs.
png_count = len(list(viz_dir.glob("*.png")))
print("Notebook validation:")
print("Jobs retained:", len(jobs_clean))
print("India jobs:", len(india_jobs))
print("Role classifications:", jobs_clean["standardized_role"].value_counts().to_dict())
print("PNG visualizations:", png_count)
print("Report:", reports_dir / "CareerPulse_Analytics_Report.md")
''')

nb = nbf.v4.new_notebook(cells=cells)
nb["metadata"] = {
    "kernelspec": {
        "display_name": "CareerPulse (.venv)",
        "language": "python",
        "name": "careerpulse",
    },
    "language_info": {"name": "python", "version": "3"},
}

notebook_path = ANALYSIS / "CareerPulse_Analytics.ipynb"
with notebook_path.open("w", encoding="utf-8") as handle:
    nbf.write(nb, handle)

print(notebook_path)
