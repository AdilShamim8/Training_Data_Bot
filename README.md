# Training_Data_Bot

```
training_data_bot/
├── .gitignore
├── requirements.txt
├── README.md
├── training_data_bot/
│   ├── __init__.py                # Package entry point (The Reception Desk)
│   ├── bot.py                     # Main TrainingDataBot class (The Factory Manager)
│   ├── models.py                  # Core Data Models using Pydantic (The Blueprints)
│   ├── core/                      # Core configurations and utilities
│   │   ├── __init__.py
│   │   ├── config.py              # settings
│   │   ├── exceptions.py          # TrainingDataBotError, ConfigurationError, etc.
│   │   └── logging.py             # get_logger, LogContext
│   ├── sources/                   # Document Highway System (Loaders)
│   │   ├── __init__.py
│   │   ├── base.py                # BaseLoader
│   │   ├── unified.py             # UnifiedLoader (Traffic Controller)
│   │   ├── document.py            # DocumentLoader (TXT, MD, HTML, CSV, DOCX, JSON)
│   │   ├── pdf.py                 # PDFLoader
│   │   └── web.py                 # WebLoader
│   ├── tasks/                     # Task execution instructions
│   │   ├── __init__.py
│   │   ├── manager.py             # TaskManager
│   │   └── generators.py          # QAGenerator, ClassificationGenerator, etc.
│   ├── preprocessing/             # Text cleaning and chunking
│   │   ├── __init__.py
│   │   └── text_preprocessor.py   # TextPreprocessor
│   ├── evaluation/                # Quality control inspectors
│   │   ├── __init__.py
│   │   └── quality_evaluator.py   # QualityEvaluator
│   ├── storage/                   # Database and export logic
│   │   ├── __init__.py
│   │   ├── exporter.py            # DatasetExporter
│   │   └── database.py            # DatabaseManager
│   ├── ai/                        # AI processing
│   │   ├── __init__.py
│   │   └── client.py              # AIClient
│   └── decodo/                    # Internet scraping services
│       ├── __init__.py
│       └── client.py              # DecodoClient
```

![Mind Map](https://github.com/AdilShamim8/Training_Data_Bot/blob/main/Training%20Data%20Bot%20Tutorial/Mind%20Map.png)


![pdf](https://github.com/AdilShamim8/Training_Data_Bot/blob/main/Training%20Data%20Bot%20Tutorial/Architecting_the_Training_Data_Bot.pdf)
