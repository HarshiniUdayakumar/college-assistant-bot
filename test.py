from rag import rag_answer

while True:
    q = input("Ask: ")
    print("Bot:", rag_answer(q))