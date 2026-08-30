"use client";
import { useEffect, useRef, useState, useCallback } from "react";
import type { ConnectionStatus } from "@/types/trading";

interface Options<T> {
  url: string;
  onMessage: (data: T) => void;
  reconnectDelayMs?: number;
}

export function useWebSocket<T>({ url, onMessage, reconnectDelayMs = 2000 }: Options<T>) {
  const [status, setStatus] = useState<ConnectionStatus>("connecting");
  const wsRef = useRef<WebSocket | null>(null);
  const onMessageRef = useRef(onMessage);
  onMessageRef.current = onMessage;

  const connect = useCallback(() => {
    const ws = new WebSocket(url);
    wsRef.current = ws;
    setStatus("connecting");

    ws.onopen = () => setStatus("live");

    ws.onmessage = (ev) => {
      try {
        const parsed = JSON.parse(ev.data) as T;
        onMessageRef.current(parsed);
      } catch {
        // malformed frame — ignore
      }
    };

    ws.onclose = () => {
      setStatus("disconnected");
      setTimeout(connect, reconnectDelayMs);
    };

    ws.onerror = () => ws.close();
  }, [url, reconnectDelayMs]);

  useEffect(() => {
    connect();
    return () => {
      wsRef.current?.close();
    };
  }, [connect]);

  // keep-alive ping every 15 s
  useEffect(() => {
    const id = setInterval(() => {
      if (wsRef.current?.readyState === WebSocket.OPEN) {
        wsRef.current.send("ping");
      }
    }, 15_000);
    return () => clearInterval(id);
  }, []);

  return status;
}
