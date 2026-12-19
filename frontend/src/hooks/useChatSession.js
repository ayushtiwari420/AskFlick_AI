import { createContext, useContext } from 'react'

export const ChatContext = createContext(null)

export function useChatSession() {
  const ctx = useContext(ChatContext)
  if (!ctx) {
    throw new Error('useChatSession must be used inside ChatProvider')
  }
  return ctx
}
