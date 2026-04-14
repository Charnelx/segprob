type WebSocketMessage =
  | { type: 'start'; image_id: string }
  | { type: 'complete'; image_id: string; duration_seconds: number; num_segments: number; eigengap_value: number }
  | { type: 'error'; image_id: string; error_message: string }
  | { type: 'analyze_start'; image_id: string }
  | { type: 'analyze_complete'; image_id: string; pca_path: string; attention_path: string; duration_seconds: number }
  | { type: 'analyze_error'; image_id: string; error_message: string }

type MessageHandler = (message: WebSocketMessage) => void

class WebSocketClient {
  private ws: WebSocket | null = null
  private handlers: Map<string, MessageHandler[]> = new Map()
  private reconnectAttempts = 0
  private maxReconnectAttempts = 5
  private pendingMessage: object | null = null

  connect(imageId: string): void {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const wsUrl = `${protocol}//${window.location.host}/api/v1/ws/segment/${imageId}`

    this.ws = new WebSocket(wsUrl)

    this.ws.onopen = () => {
      if (this.pendingMessage) {
        this.ws?.send(JSON.stringify(this.pendingMessage))
        this.pendingMessage = null
      }
    }

    this.ws.onmessage = (event) => {
      const message = JSON.parse(event.data) as WebSocketMessage
      const handlers = this.handlers.get(message.type) || []
      handlers.forEach(handler => handler(message))
    }

    this.ws.onclose = () => {
      if (this.reconnectAttempts < this.maxReconnectAttempts) {
        this.reconnectAttempts++
        setTimeout(() => this.connect(imageId), 1000 * this.reconnectAttempts)
      }
    }

    this.ws.onerror = (error) => {
      console.error('WebSocket error:', error)
    }
  }

  on(eventType: string, handler: MessageHandler): void {
    const handlers = this.handlers.get(eventType) || []
    handlers.push(handler)
    this.handlers.set(eventType, handlers)
  }

  off(eventType: string, handler: MessageHandler): void {
    const handlers = this.handlers.get(eventType) || []
    const index = handlers.indexOf(handler)
    if (index > -1) {
      handlers.splice(index, 1)
      this.handlers.set(eventType, handlers)
    }
  }

  send(data: object): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(data))
    } else {
      this.pendingMessage = data
    }
  }

  close(): void {
    if (this.ws) {
      this.ws.close()
      this.ws = null
    }
    this.handlers.clear()
    this.reconnectAttempts = 0
  }
}

export const wsClient = new WebSocketClient()
