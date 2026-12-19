import { NavLink, useNavigate } from 'react-router-dom'
import {
  Activity,
  FileText,
  MessageSquarePlus,
  Network,
  PanelLeftClose,
  PanelLeftOpen,
  Settings,
  X,
} from 'lucide-react'
import { useChatSession } from '../../hooks/useChatSession'
import ConversationList from '../chat/ConversationList'

const NAV_SECTIONS = [
  {
    label: 'KNOWLEDGE',
    items: [{ to: '/documents', label: 'Documents', icon: FileText }],
  },
  {
    label: 'PLATFORM',
    items: [
      { to: '/system-health', label: 'System Health', icon: Activity },
      { to: '/settings', label: 'Settings', icon: Settings },
    ],
  },
]

export default function Sidebar({
  collapsed = false,
  onToggleCollapse,
  onNavigate,
  showCloseButton = false,
}) {
  const navigate = useNavigate()
  const {
    conversations,
    activeConversationId,
    conversationsLoading,
    loadingMoreConversations,
    canShowMore,
    canShowLess,
    conversationsError,
    actionError,
    refreshConversations,
    showMoreConversations,
    showLessConversations,
    startNewChat,
    selectConversation,
    renameConversation,
    removeConversation,
  } = useChatSession()

  const handleNewChat = () => {
    startNewChat()
    navigate('/')
    onNavigate?.()
  }

  const handleSelectConversation = async (id) => {
    navigate('/')
    onNavigate?.()
    await selectConversation(id)
  }

  return (
    <div className="flex h-full flex-col border-r border-[#E9E6DF] bg-[#F0EEE9] text-[#24231F] select-none">
      {/* Brand header */}
      <div
        className={`flex h-12 shrink-0 items-center border-b border-[#E9E6DF] ${
          collapsed ? 'justify-center px-2' : 'justify-between px-3.5'
        }`}
      >
        <div className="flex items-center gap-2.5 overflow-hidden">
          <div
            title={collapsed ? 'Nexus AI — Workspace' : undefined}
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-[#E87936] text-white"
          >
            <Network className="h-4 w-4" aria-hidden="true" />
          </div>
          {!collapsed && (
            <div className="min-w-0 leading-tight">
              <span className="block truncate text-[13px] font-semibold tracking-tight text-[#24231F]">
                Nexus AI
              </span>
              <span className="block truncate text-[10px] font-medium text-[#858078]">
                Local Workspace
              </span>
            </div>
          )}
        </div>

        {showCloseButton ? (
          <button
            type="button"
            onClick={onNavigate}
            aria-label="Close navigation menu"
            autoFocus
            className="rounded-md p-1 text-[#858078] transition-colors hover:bg-[#E9E6DF]/70 hover:text-[#24231F] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936]"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        ) : (
          !collapsed &&
          onToggleCollapse && (
            <button
              type="button"
              onClick={onToggleCollapse}
              title="Collapse sidebar"
              aria-label="Collapse sidebar"
              className="hidden rounded-md p-1 text-[#858078] transition-colors hover:bg-[#E9E6DF]/70 hover:text-[#24231F] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936] md:inline-flex"
            >
              <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
            </button>
          )
        )}
      </div>

      {/* Expand button when collapsed */}
      {collapsed && onToggleCollapse && (
        <div className="flex shrink-0 justify-center border-b border-[#E9E6DF] py-2">
          <button
            type="button"
            onClick={onToggleCollapse}
            title="Expand sidebar"
            aria-label="Expand sidebar"
            className="rounded-md p-1.5 text-[#858078] transition-colors hover:bg-[#E9E6DF]/70 hover:text-[#24231F] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936]"
          >
            <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
      )}

      {/* Navigation: 1. New Chat -> 2. Knowledge -> 3. Platform -> 4. Recent Conversations */}
      <nav
        aria-label="Primary"
        className="flex min-h-0 flex-1 flex-col px-2 py-3"
      >
        <div className="shrink-0 space-y-4">
          {/* 1. New Chat */}
          <div>
            <button
              type="button"
              onClick={handleNewChat}
              title={collapsed ? 'New Chat' : undefined}
              className={[
                'group relative flex w-full items-center rounded-md text-[13px] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936]',
                collapsed ? 'justify-center p-2' : 'gap-2.5 px-2.5 py-1.5',
                !activeConversationId
                  ? 'bg-[#FCEBDD] font-medium text-[#24231F]'
                  : 'font-normal text-[#858078] hover:bg-[#E9E6DF]/60 hover:text-[#24231F]',
              ].join(' ')}
            >
              {!activeConversationId && !collapsed && (
                <span
                  aria-hidden="true"
                  className="absolute inset-y-1.5 left-0 w-0.5 rounded-r bg-[#E87936]"
                />
              )}
              <MessageSquarePlus
                className={`h-4 w-4 shrink-0 ${
                  !activeConversationId
                    ? 'text-[#E87936]'
                    : 'text-[#858078] group-hover:text-[#24231F]'
                }`}
                aria-hidden="true"
              />
              {!collapsed && <span className="truncate">New Chat</span>}
            </button>
          </div>

          {/* 2. Knowledge & 3. Platform */}
          {NAV_SECTIONS.map((group) => (
            <div key={group.label}>
              {!collapsed && (
                <p className="mb-1 px-2 text-[10px] font-medium tracking-wider text-[#858078] uppercase">
                  {group.label}
                </p>
              )}
              <ul className="space-y-0.5">
                {group.items.map(({ to, label, icon: Icon }) => (
                  <li key={to}>
                    <NavLink
                      to={to}
                      onClick={onNavigate}
                      title={collapsed ? label : undefined}
                      className={({ isActive }) =>
                        [
                          'group relative flex items-center rounded-md text-[13px] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936]',
                          collapsed
                            ? 'justify-center p-2'
                            : 'gap-2.5 px-2.5 py-1.5',
                          isActive
                            ? 'bg-[#FCEBDD] font-medium text-[#24231F]'
                            : 'font-normal text-[#858078] hover:bg-[#E9E6DF]/60 hover:text-[#24231F]',
                        ].join(' ')
                      }
                    >
                      {({ isActive }) => (
                        <>
                          {isActive && !collapsed && (
                            <span
                              aria-hidden="true"
                              className="absolute inset-y-1.5 left-0 w-0.5 rounded-r bg-[#E87936]"
                            />
                          )}
                          <Icon
                            className={`h-4 w-4 shrink-0 ${
                              isActive
                                ? 'text-[#E87936]'
                                : 'text-[#858078] group-hover:text-[#24231F]'
                            }`}
                            aria-hidden="true"
                          />
                          {!collapsed && (
                            <span className="truncate">{label}</span>
                          )}
                        </>
                      )}
                    </NavLink>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>

        {/* 4. Recent Conversations (independently scrollable) */}
        {!collapsed && (
          <div className="mt-4 flex min-h-0 flex-1 flex-col border-t border-[#E9E6DF] pt-3">
            <p className="shrink-0 px-2 text-[10px] font-medium tracking-wider text-[#858078] uppercase">
              Recent Conversations
            </p>
            <div className="min-h-0 flex-1 overflow-y-auto px-0.5">
              <ConversationList
                conversations={conversations}
                activeId={activeConversationId}
                loading={conversationsLoading}
                loadingMore={loadingMoreConversations}
                canShowMore={canShowMore}
                canShowLess={canShowLess}
                error={conversationsError}
                actionError={actionError}
                onRetry={refreshConversations}
                onSelect={handleSelectConversation}
                onRename={renameConversation}
                onDelete={removeConversation}
                onShowMore={showMoreConversations}
                onShowLess={showLessConversations}
              />
            </div>
          </div>
        )}
      </nav>

      {/* Bottom user/profile section (UI-only) */}
      <div
        className={`shrink-0 border-t border-[#E9E6DF] p-2.5 ${
          collapsed ? 'flex justify-center' : ''
        }`}
      >
        <div
          title={collapsed ? 'Workspace User · Local' : undefined}
          className={`flex items-center rounded-md ${
            collapsed ? 'justify-center p-1' : 'gap-2.5 px-1.5 py-1'
          }`}
        >
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-[#E9E6DF] bg-white text-[11px] font-medium text-[#24231F]">
            U
          </div>
          {!collapsed && (
            <div className="min-w-0 leading-tight">
              <p className="truncate text-[12px] font-medium text-[#24231F]">
                Workspace User
              </p>
              <p className="truncate text-[11px] text-[#858078]">
                Local session
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
