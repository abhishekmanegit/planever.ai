from __future__ import annotations

import re
from typing import Optional

_ALIASES = {
    "js": "javascript",
    "py": "python",
    "llm": "llm",
    "large language model": "llm",
    "large language models": "llm",
    "ai": "artificial intelligence",
    "c#": "csharp",
    "cpp": "c++",
    "db": "database",
    "os": "operating system",
    "ml": "machine learning",
    "ll": "linked list",
    "ds": "data structure",
    "dsa": "data structures",
}

_FACTS = {
    "llm": {
        "why": "LLMs are used because they can handle flexible language tasks without a separate rule for every case.\nThey help with chat, summarisation, drafting, translation, and code assistance.\nThey are useful when text needs to be produced or reorganised quickly.\nThey can still be wrong, so important answers need checking.",
        "more": "An LLM is a neural network trained on large amounts of text to predict and generate language.\nIt learns patterns in words, code, and structure rather than storing a simple list of answers.\nA prompt gives it context, and the model continues from that context.\nIt can sound confident even when wrong, which is why grounding and verification matter.",
        "example": "A simple LLM example is a prompt like: “Summarise this paragraph in three points.”\nThe model reads the paragraph and generates a shorter structured version.\nAnother example is autocomplete: it predicts the next likely word or code token.\nBoth work by using patterns learned during training, not by looking up a fixed answer.",
        "where": "LLMs are used in chat assistants, search summaries, translation, drafting, tutoring, and code help.\nThey are also used to classify text, extract information, and generate reports.\nThey work best with review when the stakes are high.\nThey are weaker at exact facts, live data, and tasks needing real-world action.",
        "pros": "LLMs are flexible, fast at drafting, and useful for many text-based tasks.\nThey can adapt to different styles with a short prompt.\nThey are good at first drafts and explanations, not final truth.\nHuman review is still important for accuracy and safety.",
        "cons": "LLMs can hallucinate facts, miss context, and repeat biases from training data.\nThey do not truly understand the world or have live access unless given tools.\nThey can also produce confident but incorrect answers.\nUse them as assistants, not as unquestioned authorities.",
    },
    "artificial intelligence": {
        "why": "Artificial intelligence is used to automate tasks that normally need human judgement.\nIt is useful for pattern recognition, prediction, recommendations, and language tasks.\nIt can process far more data than a person could manually.\nIt still needs careful design and review because mistakes can scale quickly.",
        "more": "Artificial intelligence is the field of building systems that perform tasks associated with human intelligence.\nMachine learning is a major part of it, where models learn patterns from data.\nOther parts include search, planning, logic, and robotics.\nModern AI is powerful at narrow tasks but not general human understanding.",
        "where": "AI is used in search engines, recommendations, spam filters, medical imaging, translation, and assistants.\nIt is common wherever there is data and a repeatable decision or prediction task.\nIt is less reliable where facts change quickly or context is missing.\nHuman oversight matters most in high-risk areas.",
    },
    "java": {
        "why": "Java is used because it is portable, strongly typed, and backed by mature libraries.\nIt runs on the JVM, so the same program can work across many systems.\nIt is common in enterprise backends, Android apps, banking systems, and large services.\nThe trade-off is that Java code is usually more verbose than Python.",
        "more": "Java is an object-oriented language that compiles to bytecode for the JVM.\nThe JVM handles memory management, so you do not manually free objects.\nClasses and interfaces shape most Java programs, and strong typing catches many errors early.\nIt is reliable for large systems, but simple scripts can feel heavy.",
        "example": "A tiny Java example is:\nclass Main { public static void main(String[] args) { System.out.println(\"Hello\"); } }\nIt prints Hello when compiled and run.\nIn real projects, you would split work into classes and use libraries for input, files, and networking.",
        "where": "Java is used in enterprise servers, Android apps, banking software, and large backend systems.\nIt is also common where long-term maintenance and strong tooling matter.\nIt is less common for tiny scripts, where Python is usually quicker.\nFor Android today, Kotlin is also a major choice.",
        "pros": "Java is portable through the JVM, strongly typed, and supported by mature tools.\nIt has large libraries for web, enterprise, and Android development.\nIts verbosity can feel slow for quick experiments.\nFor big systems, that structure is often a strength.",
        "cons": "Java can be verbose, and small programs need more setup than Python.\nBeginners must learn classes, objects, compilation, and the JVM early.\nIt is also heavier for quick scripts or tiny automations.\nThose costs usually pay off in large, long-lived projects.",
    },
    "python": {
        "why": "Python is used because its syntax is readable and it has rich libraries.\nIt is popular for automation, data analysis, machine learning, web backends, and teaching.\nYou can write small scripts quickly without boilerplate.\nThe trade-off is slower raw execution than compiled languages like C++ or Java.",
        "more": "Python is an interpreted, dynamically typed language focused on readability.\nLists, dictionaries, and functions cover many everyday tasks with little code.\nIts ecosystem is especially strong for data science, automation, and web APIs.\nDynamic typing is convenient, but tests matter because some errors appear only at runtime.",
        "example": "A tiny Python example is:\nname = \"Asha\"\nprint(\"Hello, \" + name)\nIt prints Hello, Asha.\nFrom there, loops, functions, and lists are usually the next building blocks.",
        "where": "Python is used for automation, data analysis, machine learning, web APIs, testing, and scripting.\nIt is common in education because the syntax stays close to plain English.\nIt is not ideal for performance-critical game engines or embedded firmware.\nFor those cases, C, C++, or Rust are usually better fits.",
        "pros": "Python is readable, quick to write, and has strong libraries.\nIt is excellent for automation, data work, scripting, and learning.\nIts flexibility can hide mistakes until runtime.\nGood tests and type hints help keep larger projects safe.",
        "cons": "Python is slower than compiled languages for CPU-heavy work.\nDynamic typing can allow bugs that a compiler would catch.\nMobile app development is not its strongest area.\nFor large codebases, discipline and tooling become important.",
    },
    "javascript": {
        "why": "JavaScript is used because it is the main language of web browsers.\nIt makes pages interactive and runs on servers through Node.js.\nIts ecosystem is huge, so many tools and frameworks are available.\nThe trade-off is that its type system is flexible, which can allow surprising bugs.",
        "more": "JavaScript is a mostly interpreted, dynamically typed language with first-class functions.\nIt handles browser events, DOM updates, API calls, and server-side apps.\nModern JavaScript supports modules, classes, async code, and strong tooling.\nTypeScript is often used when a project needs stricter types.",
        "example": "A tiny JavaScript example is:\nconst name = \"Asha\";\nconsole.log(\"Hello, \" + name);\nIt prints Hello, Asha in the console.\nIn a browser, the same language can respond to clicks and update the page.",
        "where": "JavaScript is used in websites, web apps, browser tools, and Node.js servers.\nFrameworks like React, Vue, and Express are built around it.\nIt is less common for native mobile or systems programming.\nFor strict large codebases, teams often choose TypeScript.",
    },
    "c++": {
        "why": "C++ is used when performance and low-level control matter.\nIt is common in game engines, compilers, simulations, and embedded systems.\nIt supports both object-oriented and low-level memory-oriented code.\nThe trade-off is a steep learning curve and more responsibility for memory safety.",
        "more": "C++ builds on C and adds classes, templates, and the standard library.\nIt gives fine control over memory and performance.\nThat control makes it powerful but also easier to introduce bugs.\nModern C++ encourages smart pointers and safer abstractions.",
        "where": "C++ is used in game engines, operating systems, compilers, robotics, and high-performance software.\nIt is a strong choice when you need speed and hardware-level control.\nFor quick scripts, Python is usually simpler.\nFor safer systems code, Rust is also popular.",
    },
    "c": {
        "why": "C is used because it is small, fast, and close to the hardware.\nIt is common in operating systems, embedded devices, drivers, and performance-critical code.\nIt gives direct control over memory through pointers.\nThe trade-off is that memory bugs are easy to create.",
        "more": "C is a procedural language with a very small core.\nIt maps closely to machine-level ideas like arrays, pointers, and structs.\nMany operating systems and language runtimes are written in it.\nIts simplicity is powerful, but it offers little built-in safety.",
        "where": "C is used in kernels, device drivers, firmware, embedded systems, and old but critical codebases.\nIt is also used where predictable performance matters.\nIt is not ideal for rapid web or data applications.\nFor those, Python, JavaScript, or Java are usually better.",
    },
    "sql": {
        "why": "SQL is used to store, query, and manage structured data.\nIt makes relationships between data clear and lets the database optimise queries.\nIt is used in almost every app that needs reliable records.\nThe trade-off is that complex queries need careful design and indexing.",
        "more": "SQL is a declarative language: you describe what data you want, not how to fetch it.\nTables, keys, joins, indexes, and transactions are its core ideas.\nA query can filter, sort, group, and combine data from many tables.\nGood schema design matters as much as the query itself.",
        "example": "A tiny SQL example is:\nSELECT name FROM students WHERE marks > 80;\nIt returns the names of students with marks above 80.\nJoins and GROUP BY are the next useful ideas to learn.",
        "where": "SQL is used in web apps, banking systems, reporting tools, analytics, and admin dashboards.\nIt fits data that has clear structure and relationships.\nIt is less natural for unstructured documents or flexible graphs.\nNoSQL databases are used in those cases.",
    },
    "stack": {
        "why": "A stack is used when the most recent item should be handled first.\nIt powers undo/redo, browser history, function calls, and expression evaluation.\nIt is simple and fast because push and pop happen at one end.\nThe trade-off is that older items are harder to reach.",
        "more": "A stack follows LIFO: last in, first out.\nThe main operations are push, pop, and peek.\nRecursive function calls also use a call stack behind the scenes.\nIt is useful when order matters, but poor when you need random access.",
        "example": "Think of a stack of plates: you add a plate on top and remove the top plate first.\nIn code, push adds an item, pop removes the latest item, and peek only looks at it.\nUndo history works this way: the latest action is undone first.\nA queue would be wrong here because it handles the oldest item first.",
        "where": "Stacks are used in undo features, browser back buttons, compilers, syntax checks, and recursion.\nThey are also used in depth-first search.\nUse a stack when the latest item matters most.\nUse a queue when the oldest item should be served first.",
    },
    "queue": {
        "why": "A queue is used when tasks should be handled in arrival order.\nIt powers printers, job workers, message brokers, and breadth-first search.\nIt is fair because the oldest waiting item goes first.\nThe trade-off is that urgent work needs a priority queue instead.",
        "more": "A queue follows FIFO: first in, first out.\nThe main operations are enqueue and dequeue.\nIt protects order when producers and consumers work at different speeds.\nIt is not good for random lookup or newest-first behaviour.",
        "where": "Queues are used in print jobs, background tasks, message systems, and breadth-first search.\nThey are useful when work arrives faster than it can be processed.\nThey keep order predictable.\nFor urgent tasks, use a priority queue.",
    },
    "recursion": {
        "why": "Recursion is used when a problem naturally breaks into smaller versions of itself.\nIt fits trees, factorials, traversal, and divide-and-conquer algorithms.\nIt can make code short and clear.\nThe risk is stack overflow or repeated work without a good base case.",
        "more": "Recursion happens when a function calls itself with a smaller input.\nEvery recursive solution needs a base case to stop.\nIt also needs progress toward that base case.\nIf either is missing, the program can run forever or overflow the stack.",
        "where": "Recursion is used in tree traversal, graph search, parsing, sorting algorithms, and mathematical definitions.\nIt is common when data is nested.\nAn iterative loop can often do the same job.\nChoose recursion when it makes the solution easier to reason about.",
    },
    "database": {
        "why": "A database is used to store, organise, and retrieve data reliably.\nIt handles queries, relationships, permissions, and backups better than plain files.\nIt is useful when many users or programs need the same data.\nThe trade-off is extra setup, design, and maintenance.",
        "more": "A database stores data in a structured way so it can be queried efficiently.\nRelational databases use tables, keys, and SQL.\nDocument databases store flexible records instead.\nThe right choice depends on structure, scale, and consistency needs.",
        "where": "Databases are used in websites, banking apps, inventory systems, analytics, and admin tools.\nThey are useful whenever data must survive restarts and be queried later.\nSmall settings files can stay in plain files.\nShared, changing data usually belongs in a database.",
    },
    "operating system": {
        "why": "An operating system manages hardware and gives programs a safe, useful interface.\nIt handles processes, memory, files, devices, and permissions.\nWithout it, every app would need its own hardware code.\nThe trade-off is complexity and overhead.",
        "more": "An operating system is a layer between hardware and applications.\nIt schedules processes, allocates memory, manages files, and controls devices.\nIt also provides user interfaces and security boundaries.\nLinux, Windows, macOS, and Android are common examples.",
        "where": "Operating systems run on laptops, phones, servers, embedded devices, and supercomputers.\nThey are needed whenever hardware must be shared by multiple programs.\nTiny embedded devices may use a very small real-time OS.\nThe core ideas are similar everywhere.",
    },
    "networking": {
        "why": "Networking is used so devices can exchange data and share resources.\nIt powers websites, APIs, messaging, video calls, and cloud services.\nProtocols give every step a common language.\nThe trade-off is that failures can happen at many layers.",
        "more": "Networking uses layered protocols such as TCP/IP, HTTP, DNS, and TLS.\nIP addresses identify devices, ports identify services, and packets carry data.\nTCP focuses on reliability, while UDP focuses on speed.\nDebugging usually means checking each layer in order.",
        "where": "Networking is used in browsers, mobile apps, cloud servers, games, calls, and IoT devices.\nAny app that talks to another machine depends on it.\nLocal apps may need very little networking knowledge.\nWeb and distributed systems need it constantly.",
    },
    "machine learning": {
        "why": "Machine learning is used when patterns are too complex to hand-code as rules.\nIt learns from examples and then predicts or decides on new data.\nIt is common in recommendations, vision, language, and fraud detection.\nThe trade-off is that data quality and bias strongly affect results.",
        "more": "Machine learning trains a model by adjusting parameters to reduce error on data.\nSupervised, unsupervised, and reinforcement learning are the main styles.\nTraining data, features, model choice, and evaluation all matter.\nA good score on training data is not enough; validation is essential.",
        "where": "Machine learning is used in recommendations, spam filtering, image recognition, speech tools, forecasting, and fraud detection.\nIt works best when there is useful data and a clear goal.\nIt is weaker when rules are simple or data is scarce.\nHuman review is important in high-risk decisions.",
    },
    "rag": {
        "why": "RAG is used to give a language model fresh or private information before it answers.\nIt reduces guessing by grounding the answer in retrieved text.\nIt is useful for documentation, search, and private knowledge bases.\nThe answer is still limited by the quality of the retrieved sources.",
        "more": "RAG stands for retrieval-augmented generation.\nA retriever finds relevant passages from documents or the web.\nThe model uses those passages as context to write a grounded answer.\nThis helps with freshness, but bad retrieval still produces bad answers.",
        "where": "RAG is used in document assistants, customer support bots, research tools, and internal knowledge search.\nIt fits cases where facts change or data is private.\nIt is not a substitute for careful evaluation.\nGood retrieval and source quality are the main requirements.",
    },
}


def _classify(question: str) -> str:
    text = question.lower()
    if "example" in text or "sample" in text:
        return "example"
    if "disadvantage" in text or "drawback" in text or " cons" in text:
        return "cons"
    if "advantage" in text or "benefit" in text or " pros" in text:
        return "pros"
    if "where" in text or "when" in text:
        return "where"
    if "why" in text or "used" in text or "use case" in text:
        return "why"
    return "more"


def followup_reply(question: str, entity: str) -> Optional[str]:
    topic = " ".join(entity.lower().split())
    topic = _ALIASES.get(topic, topic)
    topic = topic[:-1] if topic.endswith("s") and not topic.endswith("ss") else topic
    topic = " ".join(topic.split())

    entry = _FACTS.get(topic)
    if entry is None:
        return None
    intent = _classify(question)
    return entry.get(intent) or entry.get("more")
