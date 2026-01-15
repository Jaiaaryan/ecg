# 📚 Documentation Index

Welcome to the ECG Segmentation Task Pipeline! This index helps you find the right documentation for your needs.

## 🚀 Start Here

**New to this project?** → Read [OVERVIEW.md](OVERVIEW.md)
- Complete system overview
- Architecture and design principles
- Visual data flow diagram
- Getting started checklist

**Want to start immediately?** → Read [QUICK_START.md](QUICK_START.md)
- Installation steps
- Quick test
- Common usage examples
- Troubleshooting tips

## 📖 Main Documentation

### [README.md](README.md) - Complete Documentation
**When to read**: Need comprehensive information about all features

**Contains**:
- Full feature list
- Detailed module descriptions
- Complete parameter reference
- Pipeline details
- Next steps guide
- Troubleshooting section

### [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) - Project Overview
**When to read**: Want to understand project context and rationale

**Contains**:
- Project background
- Why this approach?
- Key features
- Data flow explanation
- Use cases
- Expected improvements

### [EXAMPLES.md](EXAMPLES.md) - Usage Examples
**When to read**: Need practical examples for specific tasks

**Contains**:
- 20+ real-world examples
- Basic to advanced usage
- Python API examples
- Workflow examples
- Common issues and solutions
- Tips and tricks

## 🎯 Quick Reference

### By Task

| What You Want to Do | Documentation to Read |
|---------------------|----------------------|
| Understand the system | [OVERVIEW.md](OVERVIEW.md) |
| Get started quickly | [QUICK_START.md](QUICK_START.md) |
| Learn all features | [README.md](README.md) |
| See example commands | [EXAMPLES.md](EXAMPLES.md) |
| Understand context | [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) |

### By Experience Level

| Your Level | Start Here |
|------------|-----------|
| **Beginner** - New to the project | [OVERVIEW.md](OVERVIEW.md) → [QUICK_START.md](QUICK_START.md) |
| **Intermediate** - Ready to use | [QUICK_START.md](QUICK_START.md) → [EXAMPLES.md](EXAMPLES.md) |
| **Advanced** - Need full details | [README.md](README.md) → [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) |

### By Role

| Your Role | Recommended Reading |
|-----------|---------------------|
| **Data Scientist** - Training segmentation model | [QUICK_START.md](QUICK_START.md) → [EXAMPLES.md](EXAMPLES.md) #19 |
| **Developer** - Integrating into pipeline | [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) → [README.md](README.md) |
| **Researcher** - Understanding approach | [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) → [OVERVIEW.md](OVERVIEW.md) |
| **User** - Just want to process data | [QUICK_START.md](QUICK_START.md) → [EXAMPLES.md](EXAMPLES.md) |

## 📁 File Structure

### Core Scripts
- **rectification.py** - Stage 0+1 rectification module
- **create_masks.py** - Mask generation module
- **main.py** - Main orchestrator
- **batch_process.py** - Batch processing with filters
- **test_pipeline.py** - Quick test script

### Configuration & Utilities
- **config.py** - All settings and constants
- **utils.py** - Helper functions
- **requirements.txt** - Python dependencies
- **sample_list.txt** - Example sample list

### Documentation Files
- **OVERVIEW.md** - This complete overview (START HERE)
- **QUICK_START.md** - Quick start guide
- **README.md** - Complete documentation
- **PROJECT_SUMMARY.md** - Project context and rationale
- **EXAMPLES.md** - 20+ usage examples
- **INDEX.md** - This file

## 🎓 Learning Path

### Path 1: Quick Start (15 minutes)
1. Read [QUICK_START.md](QUICK_START.md) (5 min)
2. Install dependencies (5 min)
3. Run `python test_pipeline.py` (5 min)
4. Start processing!

### Path 2: Comprehensive (45 minutes)
1. Read [OVERVIEW.md](OVERVIEW.md) (10 min)
2. Read [QUICK_START.md](QUICK_START.md) (5 min)
3. Install and test (10 min)
4. Read [EXAMPLES.md](EXAMPLES.md) (10 min)
5. Process test batch (10 min)

### Path 3: Deep Dive (2 hours)
1. Read [OVERVIEW.md](OVERVIEW.md) (10 min)
2. Read [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) (20 min)
3. Read [README.md](README.md) (30 min)
4. Read [EXAMPLES.md](EXAMPLES.md) (15 min)
5. Install, test, and process (45 min)

## 🔍 Find Information Fast

### Installation
→ [QUICK_START.md](QUICK_START.md) - Installation section
→ [requirements.txt](requirements.txt) - Dependencies list

### Usage Examples
→ [EXAMPLES.md](EXAMPLES.md) - 20+ examples
→ [QUICK_START.md](QUICK_START.md) - Common usage

### Configuration
→ [config.py](config.py) - All settings
→ [README.md](README.md) - Configuration section

### Troubleshooting
→ [QUICK_START.md](QUICK_START.md) - Common issues
→ [EXAMPLES.md](EXAMPLES.md) - Solutions section
→ [README.md](README.md) - Troubleshooting section

### API Reference
→ [README.md](README.md) - Module descriptions
→ [EXAMPLES.md](EXAMPLES.md) - Python API examples

### Project Context
→ [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) - Why this project?
→ [OVERVIEW.md](OVERVIEW.md) - Design principles

## 🎯 Common Questions

### "How do I get started?"
→ [QUICK_START.md](QUICK_START.md)

### "What does this system do?"
→ [OVERVIEW.md](OVERVIEW.md)

### "How do I process my data?"
→ [EXAMPLES.md](EXAMPLES.md)

### "Why was it built this way?"
→ [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)

### "What are all the options?"
→ [README.md](README.md)

### "I'm getting an error..."
→ [QUICK_START.md](QUICK_START.md) - Troubleshooting
→ [EXAMPLES.md](EXAMPLES.md) - Common Issues

## 📊 Documentation Map

```
┌─────────────────────────────────────────────────────────────┐
│                    START HERE                                │
│                   OVERVIEW.md                                │
│         (System architecture & getting started)              │
└────────────┬────────────────────────────┬───────────────────┘
             │                            │
    ┌────────▼────────┐          ┌───────▼──────────┐
    │  QUICK_START.md │          │ PROJECT_SUMMARY  │
    │  (Fast start)   │          │ (Project context)│
    └────────┬────────┘          └───────┬──────────┘
             │                            │
    ┌────────▼────────────────────────────▼──────────┐
    │              README.md                          │
    │      (Complete documentation)                   │
    └────────┬────────────────────────────────────────┘
             │
    ┌────────▼────────┐
    │   EXAMPLES.md   │
    │ (20+ examples)  │
    └─────────────────┘
```

## ✅ Quick Checklist

Before you start:
- [ ] Read [OVERVIEW.md](OVERVIEW.md) or [QUICK_START.md](QUICK_START.md)
- [ ] Install dependencies: `pip install -r requirements.txt`
- [ ] Run test: `python test_pipeline.py`

Ready to process:
- [ ] Choose your method: single, list, or batch
- [ ] Check [EXAMPLES.md](EXAMPLES.md) for similar use case
- [ ] Start with small sample/limit
- [ ] Review results

Ready to train:
- [ ] Generated sufficient data
- [ ] Verified quality
- [ ] Ready for model training

## 🎉 Let's Begin!

Choose your starting point:

**Just want to try it?**
```bash
python test_pipeline.py
```

**Ready to process data?**
```bash
python main.py --sample_id 1006427285 --source 0001
```

**Need more info first?**
- Quick start: [QUICK_START.md](QUICK_START.md)
- Full overview: [OVERVIEW.md](OVERVIEW.md)
- All examples: [EXAMPLES.md](EXAMPLES.md)

Happy processing! 🚀
