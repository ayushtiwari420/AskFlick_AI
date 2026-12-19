export default function WorkspacePlaceholder({ icon: Icon, title, description }) {
  return (
    <section className="rounded-lg border border-[#E9E6DF] bg-white p-6">
      <div className="flex items-start gap-3.5">
        {Icon && (
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-[#E9E6DF] bg-[#F8F7F4] text-[#858078]">
            <Icon className="h-4 w-4" aria-hidden="true" />
          </div>
        )}
        <div className="min-w-0">
          <h2 className="text-sm font-medium text-[#24231F]">{title}</h2>
          {description && (
            <p className="mt-1 text-sm leading-relaxed text-[#858078]">
              {description}
            </p>
          )}
        </div>
      </div>
    </section>
  )
}
