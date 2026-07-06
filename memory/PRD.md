# Momentum — Product Requirements Document

## Original problem statement
Design a complete gamified productivity web app combining Task Management, AI Productivity Assistant, XP-based Reward System, Habit Tracking, Progress Analytics, Deep Work sessions, and an AI Coach. Feel: Todoist + Notion + Habitica + Linear + Arc + Apple HIG.

## User personas
- **The consistent maker** — knowledge worker who ships side projects; wants intrinsic + extrinsic motivation.
- **The recovering procrastinator** — needs external rewards to push through and pattern-aware coaching.
- **The optimizer** — obsessed with metrics, streaks, and dashboards.

## Core requirements (static)
1. JWT email/password auth
2. Tasks with priorities, difficulty, XP rewards on completion
3. Habits with streaks and 14-day heatmap
4. Deep Work / Pomodoro timer with focus scoring, session logging
5. Rewards shop — 14 curated rewards across small/medium/large tiers
6. XP economy — earn from tasks, habits, focus sessions; spend on rewards
7. AI Coach powered by Claude Sonnet 4.5 via Emergent Universal LLM Key
8. AI daily plan generator + AI evening review
9. Dashboard with productivity score ring, streak, 7-day activity chart
10. Analytics with bar/line charts (tasks per day, focus minutes per day)
11. Dark + light mode with toggle (default dark)
12. Landing page + login/register

## What's implemented — 2026-02
- All P0 features above ✅
- Backend: FastAPI + MongoDB with UUID ids, ISO string datetimes
  - `/api/auth/{register,login,me}`
  - `/api/tasks` CRUD + complete
  - `/api/habits` CRUD + check
  - `/api/rewards/{catalog,redeem,history}`
  - `/api/sessions`
  - `/api/stats/dashboard`
  - `/api/ai/{chat,messages,plan-day,evening-review}` using `emergentintegrations` LlmChat + Claude Sonnet 4.5
- Frontend: React Router routes for Landing, Login, Register, Dashboard, Tasks, Habits, Rewards, Deep Work, Analytics, AI Coach, Settings
- XP formula: base by difficulty (10/25/50/100) + priority bonus + time bonus + on-time bonus
- Design system: Outfit + Satoshi + JetBrains Mono, obsidian dark + parchment light themes, amber accent (#F59E0B), electric focus (#38BDF8), streak orange (#FF5C00)

## Prioritized backlog (P1 / P2)
- P1: Streaming AI responses (SSE) for coach chat
- P1: Long-term goals hierarchy (annual → daily)
- P1: Recurring tasks + subtasks
- P1: Calendar integration + task due-date picker with shadcn Calendar
- P2: Website blocker + browser extension
- P2: Personal knowledge base with vector search
- P2: Mobile PWA
- P2: Notification engine (in-app + push)
- P2: Adaptive difficulty engine (auto-adjust task suggestions)

## Test credentials
- See `/app/memory/test_credentials.md`
