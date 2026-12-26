import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { ChatProvider } from './context/ChatContext'
import MainLayout from './layouts/MainLayout'
import Agents from './pages/Agents'
import Chat from './pages/Chat'
import CreateAgent from './pages/CreateAgent'
import Documents from './pages/Documents'
import KnowledgeBases from './pages/KnowledgeBases'
import Models from './pages/Models'
import Settings from './pages/Settings'
import SystemHealth from './pages/SystemHealth'

export default function App() {
  return (
    <ChatProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<MainLayout />}>
            <Route path="/" element={<Chat />} />
            <Route path="/agents" element={<Agents />} />
            <Route path="/agents/create" element={<CreateAgent />} />
            <Route path="/agents/new" element={<CreateAgent />} />
            <Route path="/agents/:agentId/edit" element={<CreateAgent />} />
            <Route path="/documents" element={<Documents />} />
            <Route path="/knowledge-bases" element={<KnowledgeBases />} />
            <Route path="/models" element={<Models />} />
            <Route path="/system-health" element={<SystemHealth />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </ChatProvider>
  )
}
