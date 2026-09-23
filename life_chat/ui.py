from __future__ import annotations

import threading
from datetime import datetime

import customtkinter as ctk

from life_chat.config import chat_model
from life_chat.generate import MissingAPIKey
from life_chat.ingest import IndexedChat
from life_chat.parse import Message
from life_chat.pipeline import Engine, load_engine
from life_chat.retrieve import GROUP_PERSONA

BG = "#0b141a"
SIDEBAR = "#111b21"
HEADER = "#202c33"
INCOMING = "#202c33"
OUTGOING = "#005c4b"
ACCENT = "#00a884"
TEXT = "#e9edef"
MUTED = "#8696a0"
INPUT_BG = "#2a3942"
DANGER = "#f15c6d"
HOVER = "#2a3942"


class LifeChatApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("life_chat")
        self.geometry("1180x740")
        self.minsize(920, 580)
        self.configure(fg_color=BG)

        self.engine: Engine | None = None
        self.current: IndexedChat | None = None
        self.persona_id = GROUP_PERSONA
        self.persona_map: dict[str, str] = {}
        self.history: list[Message] = []
        self.busy = False
        self.chat_buttons: dict[str, ctk.CTkButton] = {}

        self._build()
        self.after(80, self._boot)

    def _build(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        side = ctk.CTkFrame(self, fg_color=SIDEBAR, width=280, corner_radius=0)
        side.grid(row=0, column=0, sticky="nsew")
        side.grid_propagate(False)
        side.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(
            side,
            text="life_chat",
            font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"),
            text_color=ACCENT,
        ).grid(row=0, column=0, padx=18, pady=(18, 4), sticky="w")
        ctk.CTkLabel(
            side,
            text="WhatsApp RAG imitator",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=MUTED,
        ).grid(row=1, column=0, padx=18, pady=(0, 10), sticky="w")

        self.chat_list = ctk.CTkScrollableFrame(side, fg_color=SIDEBAR, corner_radius=0)
        self.chat_list.grid(row=2, column=0, sticky="nsew", padx=8, pady=4)

        self.you_label = ctk.CTkLabel(side, text="You: —", text_color=MUTED, font=ctk.CTkFont(size=12))
        self.you_label.grid(row=3, column=0, padx=18, pady=(8, 4), sticky="w")

        self.rebuild_btn = ctk.CTkButton(
            side,
            text="Rebuild index",
            fg_color=HEADER,
            hover_color=HOVER,
            command=lambda: self._boot(force=True),
        )
        self.rebuild_btn.grid(row=4, column=0, padx=18, pady=(4, 18), sticky="ew")

        main = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        main.grid(row=0, column=1, sticky="nsew")
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(main, fg_color=HEADER, height=72, corner_radius=0)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)
        header.grid_columnconfigure(0, weight=1)

        self.title_label = ctk.CTkLabel(
            header,
            text="Select a chat",
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"),
            text_color=TEXT,
            anchor="w",
        )
        self.title_label.grid(row=0, column=0, padx=16, pady=(10, 0), sticky="w")
        self.meta_label = ctk.CTkLabel(header, text="", text_color=MUTED, anchor="w")
        self.meta_label.grid(row=1, column=0, padx=16, pady=(0, 10), sticky="w")

        self.persona_menu = ctk.CTkOptionMenu(
            header,
            values=["—"],
            command=self._on_persona,
            fg_color=SIDEBAR,
            button_color=ACCENT,
            button_hover_color="#019874",
            width=220,
        )
        self.persona_menu.grid(row=0, column=1, rowspan=2, padx=16, pady=16)

        self.thread = ctk.CTkScrollableFrame(main, fg_color=BG, corner_radius=0)
        self.thread.grid(row=1, column=0, sticky="nsew")
        self.thread.grid_columnconfigure(0, weight=1)

        composer = ctk.CTkFrame(main, fg_color=HEADER, corner_radius=0)
        composer.grid(row=2, column=0, sticky="ew")
        composer.grid_columnconfigure(0, weight=1)

        self.entry = ctk.CTkEntry(
            composer,
            placeholder_text="Type a message",
            fg_color=INPUT_BG,
            border_width=0,
            height=42,
            font=ctk.CTkFont(family="Segoe UI", size=14),
        )
        self.entry.grid(row=0, column=0, padx=(16, 8), pady=12, sticky="ew")
        self.entry.bind("<Return>", self._on_send)
        self.send_btn = ctk.CTkButton(
            composer,
            text="Send",
            width=88,
            height=42,
            fg_color=ACCENT,
            hover_color="#019874",
            command=self._on_send,
        )
        self.send_btn.grid(row=0, column=1, padx=(0, 16), pady=12)

        self.status = ctk.CTkLabel(main, text="Starting…", text_color=MUTED, anchor="w")
        self.status.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 8))

    def _boot(self, force: bool = False) -> None:
        self._set_busy(True, "Indexing chats…" if force else "Loading index…")
        thread = threading.Thread(target=self._boot_worker, args=(force,), daemon=True)
        thread.start()

    def _boot_worker(self, force: bool) -> None:
        try:
            engine = load_engine(progress=lambda msg: self.after(0, lambda m=msg: self._set_status(m)), force=force)
            self.after(0, lambda: self._on_ready(engine))
        except Exception as exc:
            self.after(0, lambda: self._on_boot_error(exc))

    def _on_ready(self, engine: Engine) -> None:
        self.engine = engine
        self._render_chat_list()
        you = engine.chats[0].you if engine.chats else "—"
        self.you_label.configure(text=f"You: {you}")
        model = chat_model()
        if engine.chats:
            n = sum(len(c.messages) for c in engine.chats)
            self._set_busy(False, f"Ready · {len(engine.chats)} chats · {n} messages · {model}")
            self._select_chat(engine.chats[0].chat_id)
        else:
            self._set_busy(False, "Drop WhatsApp .zip or .txt exports into the chats folder, then Rebuild index.")
            self._notice("No chats found. Export a WhatsApp chat (without media is fine) into chats/.")

    def _on_boot_error(self, exc: Exception) -> None:
        self._set_busy(False, "Index failed")
        self._notice(f"Could not index chats: {exc}")

    def _render_chat_list(self) -> None:
        for child in self.chat_list.winfo_children():
            child.destroy()
        self.chat_buttons.clear()
        if not self.engine:
            return
        for chat in self.engine.chats:
            kind = "Group" if chat.kind == "group" else "Personal"
            label = f"{chat.title}\n{kind} · {len(chat.messages)} msgs"
            btn = ctk.CTkButton(
                self.chat_list,
                text=label,
                anchor="w",
                justify="left",
                height=58,
                fg_color=SIDEBAR,
                hover_color=HOVER,
                text_color=TEXT,
                command=lambda cid=chat.chat_id: self._select_chat(cid),
            )
            btn.pack(fill="x", pady=3)
            self.chat_buttons[chat.chat_id] = btn

    def _select_chat(self, chat_id: str) -> None:
        if not self.engine:
            return
        chat = self.engine.chat(chat_id)
        self.current = chat
        self.history = []
        self.persona_id = self.engine.default_persona(chat)
        options: list[str] = []
        self.persona_map = {}
        for pid, label in self.engine.personas(chat):
            self.persona_map[label] = pid
            options.append(label)
        if not options:
            options = ["—"]
        selected_label = next((lbl for lbl, pid in self.persona_map.items() if pid == self.persona_id), options[0])
        self.persona_menu.configure(values=options)
        self.persona_menu.set(selected_label)
        self.title_label.configure(text=chat.title)
        self.meta_label.configure(
            text=f"{'Group' if chat.kind == 'group' else 'Personal'} · {len(chat.messages)} messages · {len(chat.participants)} people"
        )
        for cid, btn in self.chat_buttons.items():
            btn.configure(fg_color=HEADER if cid == chat_id else SIDEBAR)
        self._clear_thread()
        who = "the group" if self.persona_id == GROUP_PERSONA else self.persona_id
        self._notice(
            f"You are {chat.you}. Replies are generated as {who} from retrieved WhatsApp history."
        )

    def _on_persona(self, label: str) -> None:
        self.persona_id = self.persona_map.get(label, self.persona_id)
        if self.current:
            who = "the group" if self.persona_id == GROUP_PERSONA else self.persona_id
            self._notice(f"Now imitating {who}.")

    def _on_send(self, _event=None) -> None:
        if self.busy or not self.engine or not self.current:
            return
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, "end")
        now = datetime.now().isoformat(timespec="minutes")
        user_msg = Message(timestamp=now, sender=self.current.you, text=text, kind="text")
        self.history.append(user_msg)
        self._bubble(self.current.you, text, outgoing=True)
        self._set_busy(True, "Retrieving similar chats and writing a reply…")
        thread = threading.Thread(target=self._reply_worker, args=(text,), daemon=True)
        thread.start()

    def _reply_worker(self, text: str) -> None:
        try:
            assert self.engine and self.current
            replies = self.engine.reply(self.current.chat_id, self.persona_id, self.history[:-1], text)
            self.after(0, lambda: self._on_replies(replies))
        except MissingAPIKey as exc:
            self.after(0, lambda: self._on_reply_error(str(exc)))
        except Exception as exc:
            self.after(0, lambda: self._on_reply_error(str(exc)))

    def _on_replies(self, replies: list[tuple[str, str]]) -> None:
        if not replies:
            self._notice("No reply this time. Try another message.")
        for sender, body in replies:
            now = datetime.now().isoformat(timespec="minutes")
            self.history.append(Message(timestamp=now, sender=sender, text=body, kind="text"))
            self._bubble(sender, body, outgoing=False)
        self._set_busy(False, f"Ready · {chat_model()}")
        self.entry.focus()

    def _on_reply_error(self, message: str) -> None:
        self._notice(message, error=True)
        self._set_busy(False, "Error — see the red note above")
        self.entry.focus()

    def _bubble(self, sender: str, text: str, outgoing: bool) -> None:
        row = ctk.CTkFrame(self.thread, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=4)
        fill = OUTGOING if outgoing else INCOMING
        bubble = ctk.CTkFrame(row, fg_color=fill, corner_radius=14)
        bubble.pack(side="right" if outgoing else "left", anchor="e" if outgoing else "w")
        if not outgoing:
            ctk.CTkLabel(
                bubble,
                text=sender,
                text_color=ACCENT,
                font=ctk.CTkFont(size=11, weight="bold"),
                anchor="w",
            ).pack(fill="x", padx=12, pady=(8, 0))
        ctk.CTkLabel(
            bubble,
            text=text,
            text_color=TEXT,
            justify="left",
            wraplength=520,
            font=ctk.CTkFont(family="Segoe UI", size=14),
            anchor="w",
        ).pack(fill="x", padx=12, pady=(4 if not outgoing else 10, 10))
        self._scroll_bottom()

    def _notice(self, text: str, error: bool = False) -> None:
        row = ctk.CTkFrame(self.thread, fg_color="transparent")
        row.pack(fill="x", padx=24, pady=8)
        ctk.CTkLabel(
            row,
            text=text,
            text_color=DANGER if error else MUTED,
            wraplength=640,
            justify="center",
            font=ctk.CTkFont(size=13, weight="bold" if error else "normal"),
        ).pack()
        self._scroll_bottom()

    def _clear_thread(self) -> None:
        for child in self.thread.winfo_children():
            child.destroy()

    def _scroll_bottom(self) -> None:
        self.after(40, lambda: self.thread._parent_canvas.yview_moveto(1.0))

    def _set_status(self, text: str) -> None:
        self.status.configure(text=text)

    def _set_busy(self, busy: bool, status: str) -> None:
        self.busy = busy
        self._set_status(status)
        state = "disabled" if busy else "normal"
        self.send_btn.configure(state=state)
        self.entry.configure(state=state)
        self.rebuild_btn.configure(state=state)
        self.persona_menu.configure(state=state)


def run() -> None:
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("green")
    app = LifeChatApp()
    app.mainloop()
