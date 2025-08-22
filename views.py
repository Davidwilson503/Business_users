import os
import json
import pandas as pd
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from dotenv import load_dotenv
from deep_translator import GoogleTranslator

from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings

from langchain_google_genai import ChatGoogleGenerativeAI

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ------------------ CONFIG ------------------ #
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

FULL_CONTENT_JSON = "pdf_summaries.json"
SUMMARY_FAISS_PATH = "faiss_index_summary"
CONTENT_FAISS_PATH = "faiss_index_content"
CACHE_FILE = "cache.json"
LANGUAGE_CSV = "language_code.csv"

SIMILARITY_THRESHOLD = 0.85
MAX_CONTEXT_CHARS = 8000
# -------------------------------------------- #

# ------------------ HELPERS ----------------- #
def clean_text(text: str) -> str:
    return ' '.join(text.split())

def get_language_code(language):
    if not os.path.exists(LANGUAGE_CSV):
        return None
    df = pd.read_csv(LANGUAGE_CSV)
    result = df[df["Language"].str.lower() == language.lower()]
    return result["Code"].values[0] if not result.empty else None

def find_similar_question(question_en, qa_cache):
    if not qa_cache:
        return None
    questions = list(qa_cache.keys())
    vect = TfidfVectorizer().fit(questions + [question_en])
    sims = cosine_similarity(vect.transform([question_en]), vect.transform(questions))[0]
    max_sim = sims.max()
    return questions[sims.argmax()] if max_sim >= SIMILARITY_THRESHOLD else None

def load_or_build_faiss(path, docs, embedding):
    if os.path.exists(path):
        return FAISS.load_local(path, embedding, allow_dangerous_deserialization=True)
    vectordb = FAISS.from_documents(docs, embedding)
    vectordb.save_local(path)
    return vectordb
# --------------------------------------------- #

# ------------------ DATA LOAD ---------------- #
qa_cache = {}
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        qa_cache = json.load(f)

with open(FULL_CONTENT_JSON, "r", encoding="utf-8") as f:
    full_data = json.load(f)

embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

summary_docs = [Document(page_content=clean_text(item.get("summary", "")), metadata={"index": idx})
                for idx, item in enumerate(full_data)]
content_docs = [Document(page_content=clean_text(item.get("content", "")), metadata={"index": idx})
                for idx, item in enumerate(full_data)]

summary_vectordb = load_or_build_faiss(SUMMARY_FAISS_PATH, summary_docs, embedding)
content_vectordb = load_or_build_faiss(CONTENT_FAISS_PATH, content_docs, embedding)
# ---------------------------------------------- #

# ------------------ PROMPT ------------------- #
prompt_template = """
You are a professional Banking Compliance Assistant for Indian financial regulations.
Use ONLY the provided summary and context. Do not generate from outside sources.
Answer in a clear, concise, well-formatted structure.

Summaries:
{summary}

Context:
{context}

User Question:
{question}

Response format:
1. Short Answer Summary: 1–2 sentences.
2. Details: bullet points.
3. References: list RBI circular numbers or policy names.
"""

prompt = PromptTemplate(input_variables=["summary", "context", "question"], template=prompt_template)
# ---------------------------------------------- #

# ------------------ LLM ---------------------- #
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash-lite",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.3
)
# ---------------------------------------------- #

# ------------------ MAIN VIEW ---------------- #
@csrf_exempt
def fanam_project(request):
    if request.method != "POST":
        return JsonResponse({"error": "Use POST method"}, status=405)

    try:
        raw_data = request.body.decode("utf-8")
        data = json.loads(raw_data)

        if not isinstance(data, dict):
            return JsonResponse({"error": "Invalid JSON format. Expected a JSON object."}, status=400)

        question = data.get("question", "").strip()
        language = data.get("language", "").strip()

        if not question or not language:
            return JsonResponse({"error": "Missing 'question' or 'language'."}, status=400)

        lang_code = get_language_code(language)
        if not lang_code:
            return JsonResponse({"error": "Language not supported."}, status=400)

        question_en = (GoogleTranslator(source='auto', target='en').translate(question)
                       if lang_code != "en" else question)

        similar_q = find_similar_question(question_en.lower(), qa_cache)
        if similar_q:
            english_answer = qa_cache[similar_q]
        else:
            sum_docs = summary_vectordb.as_retriever(search_kwargs={"k": 10}).get_relevant_documents(question_en)

            if sum_docs:
                idxs = [doc.metadata["index"] for doc in sum_docs]
                context = "\n\n".join(full_data[i]["content"] for i in idxs if "content" in full_data[i])
                summaries = "\n\n".join(doc.page_content for doc in sum_docs)

                full_prompt = prompt.format(summary=summaries, context=context[:MAX_CONTEXT_CHARS], question=question_en)
                result = llm.invoke(full_prompt)
                english_answer = result.content
            else:
                english_answer = "Sorry, I couldn’t find any relevant compliance information in the knowledge base."

            qa_cache[question_en.lower()] = english_answer
            with open(CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(qa_cache, f, indent=4, ensure_ascii=False)

        final_answer = (GoogleTranslator(source='en', target=lang_code).translate(english_answer)
                        if lang_code != "en" else english_answer)

        return JsonResponse({"response": final_answer}, status=200)

    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON. Please send a proper JSON body."}, status=400)
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)